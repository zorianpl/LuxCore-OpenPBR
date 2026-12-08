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

#include <algorithm>
#include <cmath>

#include "slg/lights/skyclouds.h"

using namespace std;
using namespace luxrays;
using namespace slg;

namespace {

// Same planet radius as the Prague Sky Model (PLANET_RADIUS)
const double PLANET_RADIUS = 6378000.0;
// Clouds farther than this along the view ray are not marched (they are
// hidden in the horizon haze anyway)
const double MAX_CLOUD_DISTANCE = 120000.0;
const double MAX_MARCH_LENGTH = 40000.0;
const int VIEW_STEPS = 64;
const int SUN_STEPS = 6;
// Extinction of a dense cumulus, per meter (density 1)
const float SIGMA_T = .04f;

inline float CloudSaturate(const float v) { return Clamp(v, 0.f, 1.f); }

inline float CloudRemap(const float v, const float lo, const float hi, const float newLo, const float newHi) {
	if (hi - lo == 0.f)
		return newLo;
	return newLo + (v - lo) * (newHi - newLo) / (hi - lo);
}

inline float CloudSmoothStep(const float e0, const float e1, const float x) {
	const float t = CloudSaturate((x - e0) / (e1 - e0));
	return t * t * (3.f - 2.f * t);
}

inline float HenyeyGreenstein(const float cosTheta, const float g) {
	const float g2 = g * g;
	const float denom = 1.f + g2 - 2.f * g * cosTheta;
	return (1.f - g2) / (4.f * float(M_PI) * denom * sqrtf(denom));
}

// Strong forward lobe (silver lining) + weak back scattering
inline float CloudPhase(const float cosTheta, const float scale) {
	return .75f * HenyeyGreenstein(cosTheta, .8f * scale) +
			.25f * HenyeyGreenstein(cosTheta, -.25f * scale);
}

// Ray from the planet center offset: positive root of |o + t d| = r
inline bool SphereExit(const double originRadius, const double dz, const double r, double &t) {
	const double b = originRadius * dz;
	const double c = originRadius * originRadius - r * r;
	const double disc = b * b - c;
	if (disc < 0.0)
		return false;
	t = -b + sqrt(disc);
	return t > 0.0;
}

inline float HashToFloat(u_int h) {
	h ^= h >> 16; h *= 0x7feb352dU; h ^= h >> 15; h *= 0x846ca68bU; h ^= h >> 16;
	return (h & 0xffffffU) / float(0x1000000);
}

}

//------------------------------------------------------------------------------
// SkyCloudsParams
//------------------------------------------------------------------------------

SkyCloudsParams SkyCloudsParams::FromProperties(const Properties &props, const string &prefix) {
	SkyCloudsParams p;
	p.enable = props.Get(Property(prefix + "clouds.enable")(false)).Get<bool>();
	p.coverage = Clamp(props.Get(Property(prefix + "clouds.coverage")(.4f)).Get<float>(), 0.f, 1.f);
	p.density = Max(0.f, props.Get(Property(prefix + "clouds.density")(1.f)).Get<float>());
	p.height = Max(50.f, props.Get(Property(prefix + "clouds.height")(1500.f)).Get<float>());
	p.thickness = Max(100.f, props.Get(Property(prefix + "clouds.thickness")(1800.f)).Get<float>());
	p.scale = Max(.05f, props.Get(Property(prefix + "clouds.scale")(1.f)).Get<float>());
	p.detail = Clamp(props.Get(Property(prefix + "clouds.detail")(.5f)).Get<float>(), 0.f, 1.f);
	p.seed = props.Get(Property(prefix + "clouds.seed")(0)).Get<int>();
	const Property offset = props.Get(Property(prefix + "clouds.offset")(0.f, 0.f));
	p.offsetX = offset.Get<float>(0);
	p.offsetY = offset.Get<float>(1);
	p.sunShadow = props.Get(Property(prefix + "clouds.sunshadow")(true)).Get<bool>();

	Tune &t = p.tune;
	const string tp = prefix + "clouds.tune.";
	auto getF = [&](const char *name, float &v) { v = props.Get(Property(tp + name)(v)).Get<float>(); };
	getF("weathersize", t.weatherSize); getF("weatherlo", t.weatherLo); getF("weatherhi", t.weatherHi);
	getF("perlinsize", t.perlinSize); getF("worleysize", t.worleySize); getF("worleymix", t.worleyMix);
	getF("detailsize", t.detailSize); getF("erosion", t.erosion);
	getF("sigma", t.sigma); getF("ambient", t.ambient);
	getF("msa", t.msA); getF("msb", t.msB); getF("msc", t.msC);
	t.msOctaves = props.Get(Property(tp + "msoctaves")(t.msOctaves)).Get<int>();
	getF("profilebase", t.profileBase); getF("profiletop", t.profileTop);
	getF("mintop", t.minTop); getF("detailfade", t.detailFadeDistance);
	getF("worleycarve", t.worleyCarve); getF("sharpness", t.sharpness);
	return p;
}

void SkyCloudsParams::ToProperties(Properties &props, const string &prefix) const {
	props <<
			Property(prefix + "clouds.enable")(enable) <<
			Property(prefix + "clouds.coverage")(coverage) <<
			Property(prefix + "clouds.density")(density) <<
			Property(prefix + "clouds.height")(height) <<
			Property(prefix + "clouds.thickness")(thickness) <<
			Property(prefix + "clouds.scale")(scale) <<
			Property(prefix + "clouds.detail")(detail) <<
			Property(prefix + "clouds.seed")(seed) <<
			Property(prefix + "clouds.offset")(offsetX, offsetY) <<
			Property(prefix + "clouds.sunshadow")(sunShadow);
}

//------------------------------------------------------------------------------
// SkyClouds
//------------------------------------------------------------------------------

SkyClouds::SkyClouds(const SkyCloudsParams &p, const float observerAltitude) : params(p) {
	observerRadius = PLANET_RADIUS + observerAltitude;
	baseRadius = observerRadius + params.height;
	topRadius = baseRadius + params.thickness;

	const float s = params.scale;

	// Where the clouds are: large, domain warped patches
	weatherNoise.SetSeed(params.seed);
	weatherNoise.SetNoiseType(FastNoiseLite::NoiseType_OpenSimplex2);
	weatherNoise.SetFractalType(FastNoiseLite::FractalType_FBm);
	weatherNoise.SetFractalOctaves(4);
	weatherNoise.SetFrequency(1.f / (params.tune.weatherSize * s));

	weatherWarp.SetSeed(params.seed + 101);
	weatherWarp.SetDomainWarpType(FastNoiseLite::DomainWarpType_OpenSimplex2);
	weatherWarp.SetFractalType(FastNoiseLite::FractalType_DomainWarpProgressive);
	weatherWarp.SetFractalOctaves(3);
	weatherWarp.SetFrequency(1.f / (1.6f * params.tune.weatherSize * s));
	weatherWarp.SetDomainWarpAmp(.6f * params.tune.weatherSize * s);

	// Cloud body: Perlin connectivity
	perlinNoise.SetSeed(params.seed + 202);
	perlinNoise.SetNoiseType(FastNoiseLite::NoiseType_Perlin);
	perlinNoise.SetFractalType(FastNoiseLite::FractalType_FBm);
	perlinNoise.SetFractalOctaves(4);
	perlinNoise.SetFrequency(1.f / (params.tune.perlinSize * s));

	// Cloud body: Worley billows (cauliflower look)
	worleyNoise.SetSeed(params.seed + 303);
	worleyNoise.SetNoiseType(FastNoiseLite::NoiseType_Cellular);
	worleyNoise.SetCellularDistanceFunction(FastNoiseLite::CellularDistanceFunction_Euclidean);
	worleyNoise.SetCellularReturnType(FastNoiseLite::CellularReturnType_Distance);
	worleyNoise.SetFractalType(FastNoiseLite::FractalType_FBm);
	worleyNoise.SetFractalOctaves(3);
	worleyNoise.SetFrequency(1.f / (params.tune.worleySize * s));

	// Edge erosion
	detailNoise.SetSeed(params.seed + 404);
	detailNoise.SetNoiseType(FastNoiseLite::NoiseType_Cellular);
	detailNoise.SetCellularDistanceFunction(FastNoiseLite::CellularDistanceFunction_Euclidean);
	detailNoise.SetCellularReturnType(FastNoiseLite::CellularReturnType_Distance);
	detailNoise.SetFractalType(FastNoiseLite::FractalType_FBm);
	detailNoise.SetFractalOctaves(2);
	detailNoise.SetFrequency(1.f / (params.tune.detailSize * s));
}

bool SkyClouds::ShellInterval(const Vector &dir, double &tMin, double &tMax) const {
	// The observer is assumed below the cloud base
	if (!SphereExit(observerRadius, dir.z, baseRadius, tMin))
		return false;
	if (!SphereExit(observerRadius, dir.z, topRadius, tMax))
		return false;
	return tMax > tMin;
}

float SkyClouds::Density(const float px, const float py, const float h, const bool cheap,
		const float detailWeight) const {
	const float hf = (h - params.height) / params.thickness;
	if ((hf <= 0.f) || (hf >= 1.f))
		return 0.f;

	const float x = px + params.offsetX;
	const float y = py + params.offsetY;

	// Weather map: local coverage
	float wx = x, wy = y;
	weatherWarp.DomainWarp(wx, wy);
	const SkyCloudsParams::Tune &tn = params.tune;
	const float weather = .5f + .5f * weatherNoise.GetNoise(wx, wy);
	// Where clouds may exist; more coverage = larger regions
	const float weatherMask = CloudSmoothStep(tn.weatherLo - .3f * params.coverage,
			tn.weatherHi - .3f * params.coverage, weather);
	if (weatherMask <= 0.f)
		return 0.f;

	// Perlin-Worley base shape: Worley cells give the billows
	const float perlin = CloudSaturate(.5f + .5f * perlinNoise.GetNoise(x, y, h));

	// Every cloud has its own top: taller in the middle of a cloudy region
	const float lowEdge = tn.weatherLo - .3f * params.coverage;
	const float tallness = CloudSaturate((weather - lowEdge) / Max(1.f - lowEdge, .05f));
	const float columnTop = Lerp(tallness * (.7f + .3f * perlin), tn.minTop, 1.f);
	if (hf >= columnTop)
		return 0.f;
	// Cumulus height profile: flat-ish base, rounded tapering top
	const float profile = CloudSmoothStep(0.f, tn.profileBase, hf) *
			CloudSmoothStep(columnTop, columnTop * tn.profileTop, hf);
	const float worley = CloudSaturate(1.f - (.5f + .5f * worleyNoise.GetNoise(x, y, h)));
	// Billows: Worley cells raise the cloud body and carve gaps at the cell borders
	const float perlinWorley = CloudRemap(perlin, 0.f, 1.f, worley * tn.worleyMix, 1.f) *
			(1.f - tn.worleyCarve + tn.worleyCarve * worley);

	float shape = CloudRemap(perlinWorley * profile * weatherMask, 1.f - params.coverage, 1.f, 0.f, 1.f);
	if (shape <= 0.f)
		return 0.f;

	if (!cheap && (params.detail > 0.f) && (detailWeight > 0.f)) {
		// Wispy bottom, billowy top
		const float d = CloudSaturate(1.f - (.5f + .5f * detailNoise.GetNoise(x, y, h)));
		const float erode = Lerp(CloudSaturate(hf * 3.f), d, 1.f - d);
		shape = CloudRemap(shape, erode * tn.erosion * params.detail * detailWeight, 1.f, 0.f, 1.f);
	}

	// Sharper edges: the density rises quickly inside the cloud
	return CloudSaturate(shape * tn.sharpness) * params.density;
}

float SkyClouds::SunOpticalDepth(const float x, const float y, const float h,
		const Vector &sunDir) const {
	// Distance to the top (sun above the horizon) or to the base (sun below:
	// the light enters from the cloud bottom) of the layer along the sun
	// direction (flat approximation, good enough inside a few km thick layer)
	float length;
	if (sunDir.z > .02f)
		length = (params.height + params.thickness - h) / sunDir.z;
	else if (sunDir.z < -.002f)
		length = (h - params.height) / -sunDir.z;
	else
		length = 4.f * params.thickness;
	length = Min(length, 4.f * params.thickness);
	const float dt = length / SUN_STEPS;

	float od = 0.f;
	for (int i = 0; i < SUN_STEPS; ++i) {
		const float t = (i + .5f) * dt;
		od += Density(x + sunDir.x * t, y + sunDir.y * t, h + sunDir.z * t, i > 1) * dt;
	}
	return od * params.tune.sigma;
}

Spectrum SkyClouds::Composite(const Vector &dir, const Spectrum &skyRadiance,
		const Vector &sunDir, const Spectrum &sunIrradiance,
		const Spectrum &ambientTop, const Spectrum &ambientBottom,
		const float hazeDistance, const u_int pixelHash) const {
	if (dir.z <= 0.f)
		return skyRadiance;

	double tMin, tMax;
	if (!ShellInterval(dir, tMin, tMax) || (tMin > MAX_CLOUD_DISTANCE))
		return skyRadiance;

	const double length = Min(tMax - tMin, MAX_MARCH_LENGTH);
	const float dt = float(length / VIEW_STEPS);
	const float jitter = HashToFloat(pixelHash);

	const float cosTheta = Dot(dir, sunDir);

	float transmittance = 1.f;
	Spectrum scattered;
	float weightedDistance = 0.f, weightSum = 0.f;

	for (int i = 0; i < VIEW_STEPS; ++i) {
		const double t = tMin + (i + jitter) * dt;
		// Position: horizontal coordinates along the ray, height above the
		// observer on the curved earth
		const double px = t * dir.x, py = t * dir.y;
		const double pr = sqrt(observerRadius * observerRadius + t * t +
				2.0 * observerRadius * t * dir.z);
		const float h = float(pr - observerRadius);

		// Far clouds: no fine erosion (it would only alias in the baked map)
		const float detailWeight = expf(-float(t) / params.tune.detailFadeDistance);
		const float density = Density(float(px), float(py), h, false, detailWeight);
		if (density <= 0.f)
			continue;

		const float sigmaT = density * params.tune.sigma;
		const float hf = CloudSaturate((h - params.height) / params.thickness);

		// Sun light with the multiple scattering approximation (Hillaire 2016):
		// octaves with lower extinction and less anisotropic phase
		const float odSun = SunOpticalDepth(float(px), float(py), h, sunDir);
		float sunScattering = 0.f;
		float a = 1.f, b = 1.f, c = 1.f;
		for (int o = 0; o < params.tune.msOctaves; ++o) {
			sunScattering += a * expf(-b * odSun) * CloudPhase(cosTheta, c);
			a *= params.tune.msA; b *= params.tune.msB; c *= params.tune.msC;
		}

		const Spectrum ambient = Lerp(hf, ambientBottom, ambientTop);
		const Spectrum source = sunIrradiance * sunScattering + ambient;

		// Energy conserving integration over the step (Hillaire 2016)
		const float stepTransmittance = expf(-sigmaT * dt);
		scattered += transmittance * (1.f - stepTransmittance) * source;

		weightedDistance += float(t) * transmittance * (1.f - stepTransmittance);
		weightSum += transmittance * (1.f - stepTransmittance);

		transmittance *= stepTransmittance;
		if (transmittance < .003f)
			break;
	}

	if (weightSum <= 0.f)
		return skyRadiance;

	// Aerial perspective: far clouds fade into the sky behind them
	const float cloudDistance = weightedDistance / weightSum;
	const float fade = expf(-cloudDistance / Max(hazeDistance, 1000.f));

	const Spectrum withClouds = skyRadiance * transmittance + scattered;
	return Lerp(fade, skyRadiance, withClouds);
}

float SkyClouds::Transmittance(const Vector &dir) const {
	if (dir.z <= 0.f)
		return 1.f;

	double tMin, tMax;
	if (!ShellInterval(dir, tMin, tMax))
		return 1.f;

	const double length = Min(tMax - tMin, MAX_MARCH_LENGTH);
	const int steps = 128;
	const float dt = float(length / steps);

	float od = 0.f;
	for (int i = 0; i < steps; ++i) {
		const double t = tMin + (i + .5) * dt;
		const double pr = sqrt(observerRadius * observerRadius + t * t +
				2.0 * observerRadius * t * dir.z);
		od += Density(float(t * dir.x), float(t * dir.y), float(pr - observerRadius), false) * dt;
	}
	return expf(-od * params.tune.sigma);
}
