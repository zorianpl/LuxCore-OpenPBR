/***************************************************************************
 * Copyright 1998-2026 by authors (see AUTHORS.txt)                        *
 *                                                                         *
 *   This file is part of LuxCoreRender.                                   *
 *                                                                         *
 * Licensed under the Apache License, Version 2.0 (the "License");         *
 * you may not use this file except in compliance with the License.        *
 * You may obtain a copy of the License at                                 *
 *                                                                         *
 *     http://www.apache.org/licenses/LICENSE-2.0                          *
 *                                                                         *
 * Unless required by applicable law or agreed to in writing, software     *
 * distributed under the License is distributed on an "AS IS" BASIS,       *
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.*
 * See the License for the specific language governing permissions and     *
 * limitations under the License.                                          *
 ***************************************************************************/

#include "slg/bsdf/bsdf.h"
#include "slg/scene/scene.h"
#include "slg/lights/sky3light.h"

using namespace std;
using namespace luxrays;
using namespace slg;

//------------------------------------------------------------------------------
// SkyLight3
//------------------------------------------------------------------------------

/* The sky radiance evaluation is based on the "Prague Sky Model":

   Wilkie et al., "A fitted radiance and attenuation model for realistic
   atmospheres", ACM Transactions on Graphics (Proceedings of SIGGRAPH 2021),
   40(4), 2021.

   Vevoda et al., "A Wide Spectral Range Sky Radiance Model", Computer Graphics
   Forum, 41(7), 2022.

   Implemented by Petr Vevoda (https://github.com/PetrVevoda/pragueskymodel),
   released under the Apache License 2.0. See
   src/slg/lights/data/pragueskymodel/ for the original implementation and its
   license.
*/

SkyLight3::SkyLight3() : localSunDir(0.f, 0.f, 1.f), visibility(59.4f),
		altitude(0.f), groundAlbedo(0.f), groundColor(0.f, 0.f, 0.f),
		hasGround(false), hasGroundAutoScale(true),
		mapWidth(2048), mapHeight(1024),
		useVisibilityMapCache(false), radianceMap(nullptr),
		localSunElevation(0.0), localSunAzimuth(0.0),
		channels(0), channelStart(0.0), channelWidth(0.0),
		isGroundBlack(false),
		meanRadianceY(0.f),
		skyDistribution(nullptr), visibilityMapCache(nullptr) {
}

SkyLight3::~SkyLight3() {
}

Spectrum SkyLight3::ComputeSkyRadiance(const Vector &w) const {
	// The model assumes a frame with the Z axis pointing up and the observer
	// at the origin: convert the world direction to the light local frame
	const Vector localDir = Normalize(Inverse(lightToWorld) * w);

	const auto params = model->computeParameters(
		Vector(0.0, 0.0, (double)altitude),
		Vector((double)localDir.x, (double)localDir.y, (double)localDir.z),
		localSunElevation, localSunAzimuth, (double)visibility, (double)groundAlbedo);

	// Sky radiance only: the direct sun disc is provided by the dedicated
	// sun3 light source
	double channelRadiance[64];
	if (channels > sizeof(channelRadiance) / sizeof(channelRadiance[0]))
		throw runtime_error("Unsupported number of spectral channels in the Prague Sky Model dataset: " + ToString(channels));
	for (u_int i = 0; i < channels; ++i) {
		const double wavelength = PragueSkyModelChannelWavelength(i, channelStart, channelWidth);
		channelRadiance[i] = model->skyRadiance(params, wavelength);
	}

	return PragueSkyModelToSpectrum(channelRadiance, channels, channelStart, channelWidth);
}

Spectrum SkyLight3::ComputeRadiance(const Vector &w) const {
	if (!bakedPixels.empty())
		return LookUpBakedMap(w);

	return ComputeSkyAndGround(w);
}

Spectrum SkyLight3::LookUpBakedMap(const Vector &w) const {
	float s, t;
	ToLatLongMapping(w, &s, &t);

	// Bilinear lookup, texel centers at (x + .5) / W, (y + .5) / H as baked
	const float fx = s * mapWidth - .5f;
	const float fy = Clamp(t * mapHeight - .5f, 0.f, mapHeight - 1.f);
	const int x0 = (int)floorf(fx);
	const int y0 = Min((int)floorf(fy), (int)mapHeight - 1);
	const int y1 = Min(y0 + 1, (int)mapHeight - 1);
	const float ax = fx - x0, ay = fy - y0;
	const u_int xa = (u_int)((x0 % (int)mapWidth + (int)mapWidth) % (int)mapWidth);
	const u_int xb = (xa + 1) % mapWidth;

	auto texel = [&](const u_int x, const u_int y) {
		const float *p = &bakedPixels[(x + y * mapWidth) * 3];
		return Spectrum(p[0], p[1], p[2]);
	};

	return Lerp(ay,
			Lerp(ax, texel(xa, y0), texel(xb, y0)),
			Lerp(ax, texel(xa, y1), texel(xb, y1)));
}

Spectrum SkyLight3::ComputeSkyAndGround(const Vector &w) const {
	if (hasGround && (Dot(w, absoluteUpDir) < 0.f)) {
		// Lower hemisphere
		return scaledGroundColor;
	} else
		return temperatureScale * gain * ComputeSkyRadiance(w);
}

void SkyLight3::Preprocess() {
	EnvLightSource::Preprocess();

	absoluteSunDir = Normalize(lightToWorld * localSunDir);
	absoluteUpDir = Normalize(lightToWorld * Vector(0.f, 0.f, 1.f));

	// Sun elevation and azimuth in the light local frame, as expected by
	// PragueSkyModel::computeParameters()
	const Vector localSunDirN = Normalize(localSunDir);
	localSunElevation = asin(Clamp((double)localSunDirN.z, -1.0, 1.0));
	localSunAzimuth = atan2((double)localSunDirN.y, (double)localSunDirN.x);

	// Load the dataset (shared between all Prague Sky Model based lights)
	model = GetPragueSkyModel(datasetFile);

	const auto available = model->getAvailableData();
	channels = (u_int)available.channels;
	channelStart = available.channelStart;
	channelWidth = available.channelWidth;

	if (hasGroundAutoScale)
		scaledGroundColor = temperatureScale * gain * ComputeSkyRadiance(absoluteUpDir).Y() * groundColor;
	else
		scaledGroundColor = groundColor;

	isGroundBlack = (hasGround && groundColor.Black());

	//----------------------------------------------------------------------
	// Bake the dome radiance into a lat-long ImageMap. The map is used by
	// OpenCL/CUDA rendering and, as luminance, for the light
	// Distribution2D.
	//----------------------------------------------------------------------

	ImageMapConfig imgMapConfig;
	imgMapConfig.SetStorageType(ImageMapStorage::FLOAT);

	radianceImageMap = ImageMap::AllocImageMap(3, mapWidth, mapHeight, imgMapConfig);

	float *pixels = (float *)radianceImageMap->GetStorage().GetPixelsData();
	vector<float> distributionData(mapWidth * mapHeight);

	// A black ground allows to skip the model evaluation of the lower
	// hemisphere only if the light is not rotated
	const bool skipGroundRows = isGroundBlack && (absoluteUpDir.z > .999f);
	#pragma omp parallel for schedule(static, 1)
	for (int y = 0; y < (int)mapHeight; ++y) {
		const bool belowHorizonRow = (y > (int)(mapHeight / 2));
		// sin(theta) at the row center: the solid angle of a texel is
		// proportional to it (the lat-long mapping is uniform in theta,
		// not in cos(theta))
		const float sinTheta = sinf(M_PI * (y + .5f) / mapHeight);
		for (u_int x = 0; x < mapWidth; ++x) {
			const u_int index = x + y * mapWidth;

			Spectrum radiance;
			if (skipGroundRows && belowHorizonRow) {
				// Black ground: nothing to evaluate
			} else {
				// The texel (x, y) must hold the radiance of the
				// direction mapped to u=(x+.5)/W, v=(y+.5)/H by the
				// lat-long mapping: this is the convention used both by
				// the OpenCL/CUDA kernels (EnvLightSource_ToLatLongMapping
				// + ImageMap_GetSpectrum) and by the CPU lat-long pdf to
				// look the map up (a standard equirectangular mapping,
				// uniform in theta with the zenith in row 0)
				Vector dir;
				FromLatLongMapping(
						(x + .5f) / mapWidth,
						(y + .5f) / mapHeight,
						&dir);
				radiance = ComputeRadiance(dir);
			}

			pixels[index * 3 + 0] = radiance.c[0];
			pixels[index * 3 + 1] = radiance.c[1];
			pixels[index * 3 + 2] = radiance.c[2];

			// Weight the texel luminance by its solid angle so that the
			// Distribution2D pdf (per unit u/v, converted to per solid
			// angle with the lat-long mapping pdf) is proportional to the
			// radiance
			distributionData[index] = radiance.Y() * sinTheta;
		}
	}

	if (cloudsParams.enable) {
		BakeClouds(pixels);

		// The distribution follows the clouds too
		for (int y = 0; y < (int)mapHeight; ++y) {
			const float sinTheta = sinf(M_PI * (y + .5f) / mapHeight);
			for (u_int x = 0; x < mapWidth; ++x) {
				const u_int index = x + y * mapWidth;
				distributionData[index] = Spectrum(pixels[index * 3],
						pixels[index * 3 + 1], pixels[index * 3 + 2]).Y() * sinTheta;
			}
		}

		bakedPixels.assign(pixels, pixels + mapWidth * mapHeight * 3);
	} else
		bakedPixels.clear();

	radianceImageMap->Preprocess();

	skyDistribution = std::make_unique<Distribution2D>(distributionData.data(), mapWidth, mapHeight);

	// The mean dome luminance over the sphere, used by GetPower() without
	// any further model evaluation. distributionData[] holds the texel
	// luminance weighted by sin(theta) (i.e. by the texel solid angle), so
	// its sum is the integral of the luminance over the sphere up to the
	// constant factor sin(pi/(2*H))/W
	meanRadianceY = 0.f;
	for (u_int i = 0; i < mapWidth * mapHeight; ++i)
		meanRadianceY += distributionData[i];
	meanRadianceY *= sinf(M_PI / (2.f * mapHeight)) / mapWidth;
}

void SkyLight3::BakeClouds(float *pixels) const {
	const SkyClouds clouds(cloudsParams, altitude);

	const Vector localSunDirN = Normalize(localSunDir);
	const Spectrum scale = temperatureScale * gain;

	// Sun irradiance at the clouds: disc radiance after the atmosphere times
	// the disc solid angle (SUN_RADIUS of the model)
	// The clouds are higher than the observer: they still see the sun when it
	// is already below the observer horizon (by the horizon dip at the cloud
	// height). The sun color/strength at the clouds is taken from the model
	// as seen from the ground at the elevation the sun has above the cloud
	// local horizon (very red near 0: sunset glow on the cloud bottoms).
	const double cloudHeight = (double)cloudsParams.height + .5 * (double)cloudsParams.thickness;
	const double planetRadius = 6378000.0;
	const double cloudDip = acos(planetRadius / (planetRadius + cloudHeight));
	const double cloudSunElevation = localSunElevation + cloudDip;

	Spectrum sunIrradiance;
	if (cloudSunElevation > 0.0) {
		const double evalElevation = Max(cloudSunElevation, .002);
		const double ce = cos(evalElevation);
		const Vector evalDir((float)(ce * cos(localSunAzimuth)), (float)(ce * sin(localSunAzimuth)), (float)sin(evalElevation));
		const auto params = model->computeParameters(
			Vector(0.0, 0.0, (double)altitude),
			Vector((double)evalDir.x, (double)evalDir.y, (double)evalDir.z),
			evalElevation, localSunAzimuth, (double)visibility, (double)groundAlbedo);
		// Reference: the sun at the zenith (almost no atmosphere in between)
		const auto zenithParams = model->computeParameters(
			Vector(0.0, 0.0, (double)altitude), Vector(0.0, 0.0, 1.0),
			.5 * M_PI, localSunAzimuth, (double)visibility, (double)groundAlbedo);
		// Less air above the clouds: optical depth scaled by the air density
		// at the cloud height (scale height 8.4 km)
		const double airScale = exp(-cloudHeight / 8400.0);

		vector<double> channelRadiance(channels);
		for (u_int i = 0; i < channels; ++i) {
			const double wavelength = PragueSkyModelChannelWavelength(i, channelStart, channelWidth);
			const double ground = model->sunRadiance(params, wavelength);
			const double zenith = model->sunRadiance(zenithParams, wavelength);
			if (zenith > 0.0 && ground > 0.0) {
				const double ratio = Min(ground / zenith, 1.0);
				channelRadiance[i] = zenith * pow(ratio, airScale);
			} else
				channelRadiance[i] = ground;
		}
		const double sunRadius = 0.004654793;
		sunIrradiance = scale * PragueSkyModelToSpectrum(&channelRadiance[0], channels, channelStart, channelWidth) *
				float(M_PI * sunRadius * sunRadius);
	}

	// Ambient light: sky above the clouds, ground (lit by the sun) below
	const Spectrum zenith = scale * ComputeSkyRadiance(absoluteUpDir);
	const Spectrum ambientTop = cloudsParams.tune.ambient * zenith;
	const Spectrum ambientBottom = .3f * cloudsParams.tune.ambient * zenith +
			sunIrradiance * (Max(0.f, localSunDirN.z) * groundAlbedo * float(INV_PI));

	// Direction of the light at the clouds: never more than the cloud horizon
	// dip below the horizontal (the light reaching the bottoms comes from there)
	Vector cloudSunDir = localSunDirN;
	if (cloudSunElevation > 0.0 && localSunElevation < 0.0) {
		const double ce = cos(localSunElevation);
		cloudSunDir = Vector((float)(ce * cos(localSunAzimuth)), (float)(ce * sin(localSunAzimuth)),
				(float)sin(localSunElevation));
	}

	// Meteorological visibility -> distance at which the haze hides 1/e of
	// the cloud contrast (Koschmieder)
	const float hazeDistance = visibility * 1000.f / 3.912f;

	const Transform worldToLight = Inverse(lightToWorld);
	#pragma omp parallel for schedule(dynamic, 1)
	for (int y = 0; y < (int)mapHeight; ++y) {
		for (u_int x = 0; x < mapWidth; ++x) {
			Vector dir;
			FromLatLongMapping((x + .5f) / mapWidth, (y + .5f) / mapHeight, &dir);
			const Vector localDir = Normalize(worldToLight * dir);
			if (localDir.z <= 0.f)
				continue;

			const u_int index = x + y * mapWidth;
			const Spectrum sky(pixels[index * 3], pixels[index * 3 + 1], pixels[index * 3 + 2]);
			const Spectrum result = clouds.Composite(localDir, sky, cloudSunDir,
					sunIrradiance, ambientTop, ambientBottom, hazeDistance, index * 2654435761U);

			pixels[index * 3 + 0] = result.c[0];
			pixels[index * 3 + 1] = result.c[1];
			pixels[index * 3 + 2] = result.c[2];
		}
	}
}

void SkyLight3::RegisterRadianceImageMap(ImageMapCache &imgMapCache) {
	if (!radianceImageMap)
		throw runtime_error("Sky3 light '" + GetName() +
				"': the radiance image map has not been baked");

	radianceImageMap->SetName("LUXCORE_SKY3_RADIANCE_MAP_" + GetName());

	// Add the image map to the cache
	radianceMap = ImageMapPtr(std::addressof(imgMapCache.DefineImageMap(std::move(radianceImageMap))));
}

std::tuple<luxrays::Distribution2DRef, EnvLightVisibilityCacheRPtr>
SkyLight3::GetPreprocessedData(float *absoluteUpDirData,
		float *scaledGroundColorData, int *hasGroundData) const {
	if (absoluteUpDirData) {
		absoluteUpDirData[0] = absoluteUpDir.x;
		absoluteUpDirData[1] = absoluteUpDir.y;
		absoluteUpDirData[2] = absoluteUpDir.z;
	}

	if (scaledGroundColorData) {
		scaledGroundColorData[0] = scaledGroundColor.c[0];
		scaledGroundColorData[1] = scaledGroundColor.c[1];
		scaledGroundColorData[2] = scaledGroundColor.c[2];
	}

	if (hasGroundData)
		*hasGroundData = hasGround;

	return std::make_tuple(
		std::ref(*skyDistribution), std::ref(visibilityMapCache)
	);
}

float SkyLight3::GetPower(SceneConstRef scene) const {
	const float envRadius = GetEnvRadius(scene);

	// Same value the dome baking loop computed for the light
	// Distribution2D, without any further model evaluation
	return meanRadianceY * (4.f * M_PI * envRadius * envRadius) * 2.f * M_PI;
}

Spectrum SkyLight3::GetRadiance(SceneConstRef scene,
		const BSDF *bsdf, const Vector &dir,
		float *directPdfA, float *emissionPdfW) const {
	const Vector globalDir = -dir;
	float u, v, latLongMappingPdf;
	ToLatLongMapping(globalDir, &u, &v, &latLongMappingPdf);
	if (latLongMappingPdf == 0.f)
		return Spectrum();

	const float distPdf = skyDistribution->Pdf(u, v);
	if (directPdfA) {
		if (!bsdf)
			*directPdfA = 0.f;
		else if (visibilityMapCache && visibilityMapCache->IsCacheEnabled(*bsdf)) {
			*directPdfA =  visibilityMapCache->Pdf(*bsdf, u, v) * latLongMappingPdf;
		} else
			*directPdfA = distPdf * latLongMappingPdf;
	}

	if (emissionPdfW) {
		const float envRadius = GetEnvRadius(scene);
		*emissionPdfW = distPdf * latLongMappingPdf / (M_PI * envRadius * envRadius);
	}

	return ComputeRadiance(globalDir);
}

Spectrum SkyLight3::Emit(SceneConstRef scene,
		const float time, const float u0, const float u1,
		const float u2, const float u3, const float passThroughEvent,
		Ray &ray, float &emissionPdfW,
		float *directPdfA, float *cosThetaAtLight) const {
	float uv[2];
	float distPdf;
	skyDistribution->SampleContinuous(u0, u1, uv, &distPdf);
	if (distPdf == 0.f)
		return Spectrum();

	Vector globalDir;
	float latLongMappingPdf;
	FromLatLongMapping(uv[0], uv[1], &globalDir, &latLongMappingPdf);
	if (latLongMappingPdf == 0.f)
		return Spectrum();

	// Compute the ray direction
	const Vector rayDir = -globalDir;

	// Compute the ray origin
	Vector x, y;
	CoordinateSystem(-rayDir, &x, &y);
	float d1, d2;
	ConcentricSampleDisk(u2, u3, &d1, &d2);

	const Point worldCenter = scene.GetDataSet().GetBSphere().center;
	const float envRadius = GetEnvRadius(scene);
	const Point pDisk = worldCenter + envRadius * (d1 * x + d2 * y);
	const Point rayOrig = pDisk - envRadius * rayDir;

	// Compute InfiniteLight ray weight
	emissionPdfW = distPdf * latLongMappingPdf / (M_PI * envRadius * envRadius);

	if (directPdfA)
		*directPdfA = distPdf * latLongMappingPdf;

	if (cosThetaAtLight)
		*cosThetaAtLight = Dot(Normalize(worldCenter - rayOrig), rayDir);

	const Spectrum result = ComputeRadiance(-rayDir);
	assert (!result.IsNaN() && !result.IsInf() && !result.IsNeg());

	ray.Update(rayOrig, rayDir, time);

	return result;
}

Spectrum SkyLight3::Illuminate(SceneConstRef scene, const BSDF &bsdf,
		const float time, const float u0, const float u1, const float passThroughEvent,
		Ray &shadowRay, float &directPdfW,
		float *emissionPdfW, float *cosThetaAtLight) const {
	float uv[2];
	float distPdf;
	if (visibilityMapCache && visibilityMapCache->IsCacheEnabled(bsdf))
		visibilityMapCache->Sample(bsdf, u0, u1, uv, &distPdf);
	else
		skyDistribution->SampleContinuous(u0, u1, uv, &distPdf);
	if (distPdf == 0.f)
		return Spectrum();

	Vector shadowRayDir;
	float latLongMappingPdf;
	FromLatLongMapping(uv[0], uv[1], &shadowRayDir, &latLongMappingPdf);
	if (latLongMappingPdf == 0.f)
		return Spectrum();

	const Point worldCenter = scene.GetDataSet().GetBSphere().center;
	const float envRadius = GetEnvRadius(scene);

	const Point shadowRayOrig = bsdf.GetRayOrigin(shadowRayDir);
	const Vector toCenter(worldCenter - shadowRayOrig);
	const float centerDistanceSquared = Dot(toCenter, toCenter);
	const float approach = Dot(toCenter, shadowRayDir);
	const float shadowRayDistance = approach + sqrtf(Max(0.f, envRadius * envRadius -
		centerDistanceSquared + approach * approach));

	const Point emisPoint(shadowRayOrig + shadowRayDistance * shadowRayDir);
	const Normal emisNormal(Normalize(worldCenter - emisPoint));

	const float cosAtLight = Dot(emisNormal, -shadowRayDir);
	if (cosAtLight < DEFAULT_COS_EPSILON_STATIC)
		return Spectrum();
	if (cosThetaAtLight)
		*cosThetaAtLight = cosAtLight;

	directPdfW = distPdf * latLongMappingPdf;
	assert (!isnan(directPdfW) && !isinf(directPdfW) && (directPdfW > 0.f));

	if (emissionPdfW)
		*emissionPdfW = distPdf * latLongMappingPdf / (M_PI * envRadius * envRadius);

	shadowRay = Ray(shadowRayOrig, shadowRayDir, 0.f, shadowRayDistance, time);

	return ComputeRadiance(shadowRayDir);
}

UV SkyLight3::GetEnvUV(const luxrays::Vector &dir) const {
	UV uv;
	const Vector w = -dir;
	ToLatLongMapping(w, &uv.u, &uv.v);

	return uv;
}

void SkyLight3::UpdateVisibilityMap(SceneConstRef scene, const bool useRTMode) {
	visibilityMapCache.reset();

	if (useRTMode)
		return;

	if (useVisibilityMapCache) {

		// Build a luminance map of the sky
		ImageMapUPtr luminanceMapImage(ImageMap::AllocImageMap(1,
				EnvLightVisibilityCache::defaultLuminanceMapWidth, EnvLightVisibilityCache::defaultLuminanceMapHeight,
				ImageMapConfig()));

		float *pixels = (float *)luminanceMapImage->GetStorage().GetPixelsData();
		for (u_int y = 0; y < EnvLightVisibilityCache::defaultLuminanceMapHeight; ++y) {
			for (u_int x = 0; x < EnvLightVisibilityCache::defaultLuminanceMapWidth; ++x)
				pixels[x + y * EnvLightVisibilityCache::defaultLuminanceMapWidth] = ComputeRadiance(UniformSampleSphere(
						(y + .5f) / EnvLightVisibilityCache::defaultLuminanceMapHeight,
						(x + .5f) / EnvLightVisibilityCache::defaultLuminanceMapWidth)).Y();
		}

		visibilityMapCache = std::make_unique<EnvLightVisibilityCache>(
			scene, this, std::move(luminanceMapImage), visibilityMapCacheParams
		);
		visibilityMapCache->Build();
	}
}

PropertiesUPtr SkyLight3::ToProperties(const ImageMapCache &imgMapCache, const bool useRealFileName) const {
	const string prefix = "scene.lights." + GetName();
	PropertiesUPtr props = EnvLightSource::ToProperties(imgMapCache, useRealFileName);

	props->Set(Property(prefix + ".type")("sky3"));
	props->Set(Property(prefix + ".dir")(localSunDir));
	props->Set(Property(prefix + ".dataset")(datasetFile));
	props->Set(Property(prefix + ".visibility")(visibility));
	props->Set(Property(prefix + ".altitude")(altitude));
	props->Set(Property(prefix + ".groundalbedo")(groundAlbedo));
	props->Set(Property(prefix + ".ground.enable")(hasGround));
	props->Set(Property(prefix + ".ground.color")(groundColor));
	props->Set(Property(prefix + ".ground.autoscale")(hasGroundAutoScale));
	props->Set(Property(prefix + ".envmap.width")(mapWidth));
	props->Set(Property(prefix + ".envmap.height")(mapHeight));
	cloudsParams.ToProperties(*props, prefix + ".");

	props->Set(Property(prefix + ".visibilitymapcache.enable")(useVisibilityMapCache));
	if (useVisibilityMapCache)
		*props << EnvLightVisibilityCache::Params2Props(prefix, visibilityMapCacheParams);

	return props;
}
// vim: autoindent noexpandtab tabstop=4 shiftwidth=4
