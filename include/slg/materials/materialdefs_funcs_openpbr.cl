#line 2 "materialdefs_funcs_openpbr.cl"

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

//------------------------------------------------------------------------------
// OpenPBR Surface material (GPU version of src/slg/materials/openpbr.cpp,
// keep the two in sync). GPU paths are traced from the eye only, so the
// fromLight branches of the CPU version are not needed here.
//------------------------------------------------------------------------------

#define OPBR_MIN_ALPHA 1e-3f

#define OPBR_LOBE_FUZZ 0
#define OPBR_LOBE_COAT 1
#define OPBR_LOBE_METAL 2
#define OPBR_LOBE_SPEC 3
#define OPBR_LOBE_DIFF 4
#define OPBR_LOBE_TRANS 5
#define OPBR_LOBE_COUNT 6

typedef struct {
	float baseWeight, metalness, diffuseRoughness;
	float3 baseColor;
	float specWeight, specAlphaX, specAlphaY, specIor;
	float3 specColor;
	float sssWeight;
	float3 sssColor;
	float coatWeight, coatAlpha, coatIor, coatDarkening;
	float3 coatColor;
	float fuzzWeight, fuzzRoughness;
	float3 fuzzColor;
	int thinWalled;

	// Derived values
	float specEta, coatEta;
	float3 metalF0, diffColor, sssReflColor, sssTransColor;
	float fuzzAlbedo;
} OpenPBRParams;

OPENCL_FORCE_INLINE float OpenPBR_Lum(const float3 s) {
	return .2126f * s.x + .7152f * s.y + .0722f * s.z;
}

OPENCL_FORCE_INLINE float OpenPBR_GGX_D(const float3 h, const float ax, const float ay) {
	if (h.z <= 0.f)
		return 0.f;
	const float e = Sqr(h.x / ax) + Sqr(h.y / ay) + Sqr(h.z);
	return 1.f / (M_PI_F * ax * ay * e * e);
}

OPENCL_FORCE_INLINE float OpenPBR_GGX_Lambda(const float3 w, const float ax, const float ay) {
	const float z2 = Sqr(w.z);
	if (z2 <= 0.f)
		return 0.f;
	const float a2t2 = (Sqr(ax * w.x) + Sqr(ay * w.y)) / z2;
	return .5f * (-1.f + sqrt(1.f + a2t2));
}

OPENCL_FORCE_INLINE float OpenPBR_GGX_G1(const float3 w, const float ax, const float ay) {
	return 1.f / (1.f + OpenPBR_GGX_Lambda(w, ax, ay));
}

OPENCL_FORCE_INLINE float OpenPBR_GGX_G2(const float3 wi, const float3 wo, const float ax, const float ay) {
	return 1.f / (1.f + OpenPBR_GGX_Lambda(wi, ax, ay) + OpenPBR_GGX_Lambda(wo, ax, ay));
}

// Heitz 2018, sampling the distribution of visible normals
OPENCL_FORCE_INLINE float3 OpenPBR_GGX_SampleVNDF(const float3 wo, const float ax, const float ay,
		const float u0, const float u1) {
	const float3 vh = normalize(MAKE_FLOAT3(ax * wo.x, ay * wo.y, wo.z));
	const float lensq = Sqr(vh.x) + Sqr(vh.y);
	const float3 t1 = (lensq > 0.f) ? (MAKE_FLOAT3(-vh.y, vh.x, 0.f) / sqrt(lensq)) : MAKE_FLOAT3(1.f, 0.f, 0.f);
	const float3 t2 = cross(vh, t1);
	const float r = sqrt(u0);
	const float phi = 2.f * M_PI_F * u1;
	const float p1 = r * cos(phi);
	float p2 = r * sin(phi);
	const float s = .5f * (1.f + vh.z);
	p2 = (1.f - s) * sqrt(fmax(0.f, 1.f - Sqr(p1))) + s * p2;
	const float3 nh = p1 * t1 + p2 * t2 + sqrt(fmax(0.f, 1.f - Sqr(p1) - Sqr(p2))) * vh;
	return normalize(MAKE_FLOAT3(ax * nh.x, ay * nh.y, fmax(1e-6f, nh.z)));
}

OPENCL_FORCE_INLINE float OpenPBR_GGX_ReflPdf(const float3 wo, const float3 h, const float ax, const float ay) {
	if (wo.z <= 0.f)
		return 0.f;
	return OpenPBR_GGX_G1(wo, ax, ay) * OpenPBR_GGX_D(h, ax, ay) / (4.f * wo.z);
}

// Unpolarized Fresnel reflectance of a dielectric, eta = n_inside / n_outside
OPENCL_FORCE_INLINE float OpenPBR_FresnelDielectric(float cosI, float eta) {
	cosI = clamp(cosI, -1.f, 1.f);
	if (cosI < 0.f) {
		eta = 1.f / eta;
		cosI = -cosI;
	}
	const float sin2T = (1.f - Sqr(cosI)) / Sqr(eta);
	if (sin2T >= 1.f)
		return 1.f;
	const float cosT = sqrt(fmax(0.f, 1.f - sin2T));
	const float rs = (cosI - eta * cosT) / (cosI + eta * cosT);
	const float rp = (eta * cosI - cosT) / (eta * cosI + cosT);
	return .5f * (Sqr(rs) + Sqr(rp));
}

OPENCL_FORCE_INLINE float OpenPBR_FresnelDielectricAvg(const float eta) {
	return (eta - 1.f) / (4.08567f + 1.00071f * eta);
}

// F82 tint metal Fresnel (Kutz 2021, as in OpenPBR)
OPENCL_FORCE_INLINE float3 OpenPBR_FresnelF82(const float cosI, const float3 f0, const float3 tint) {
	const float mu = clamp(cosI, 0.f, 1.f);
	const float muBar = 1.f / 7.f;
	const float denom = muBar * pow(1.f - muBar, 6.f);
	const float3 one = WHITE;
	const float3 fSchlickBar = f0 + (one - f0) * pow(1.f - muBar, 5.f);
	const float3 a = fSchlickBar * (one - tint) / denom;
	const float3 fSchlick = f0 + (one - f0) * pow(1.f - mu, 5.f);
	return Spectrum_Clamp(fSchlick - a * (mu * pow(1.f - mu, 6.f)));
}

// Charlie sheen distribution (Estevez, Kulla 2017)
OPENCL_FORCE_INLINE float OpenPBR_Charlie_D(const float3 h, const float r) {
	const float invR = 1.f / fmax(r, .07f);
	const float sin2 = fmax(0.f, 1.f - Sqr(h.z));
	return (2.f + invR) * pow(sin2, .5f * invR) * (.5f * M_1_PI_F);
}

OPENCL_FORCE_INLINE float3 OpenPBR_Darken(const float3 c, const float k, const float darkening) {
	const float3 r = MAKE_FLOAT3(
			c.x * (1.f - k) / fmax(1e-4f, 1.f - c.x * k),
			c.y * (1.f - k) / fmax(1e-4f, 1.f - c.y * k),
			c.z * (1.f - k) / fmax(1e-4f, 1.f - c.z * k));
	return Lerp3(darkening, c, r);
}

OPENCL_FORCE_INLINE void OpenPBR_GetParams(__global const Material* restrict material,
		__global const HitPoint *hitPoint, OpenPBRParams *p
		MATERIALS_PARAM_DECL) {
	p->baseWeight = fmax(0.f, Texture_GetFloatValue(material->openpbr.baseWeightTexIndex, hitPoint TEXTURES_PARAM));
	p->baseColor = Spectrum_Clamp(Texture_GetSpectrumValue(material->openpbr.baseColorTexIndex, hitPoint TEXTURES_PARAM));
	p->metalness = clamp(Texture_GetFloatValue(material->openpbr.baseMetalnessTexIndex, hitPoint TEXTURES_PARAM), 0.f, 1.f);
	p->diffuseRoughness = clamp(Texture_GetFloatValue(material->openpbr.baseDiffuseRoughnessTexIndex, hitPoint TEXTURES_PARAM), 0.f, 1.f);

	p->specWeight = fmax(0.f, Texture_GetFloatValue(material->openpbr.specWeightTexIndex, hitPoint TEXTURES_PARAM));
	p->specColor = Spectrum_Clamp(Texture_GetSpectrumValue(material->openpbr.specColorTexIndex, hitPoint TEXTURES_PARAM));
	const float r = clamp(Texture_GetFloatValue(material->openpbr.specRoughnessTexIndex, hitPoint TEXTURES_PARAM), 0.f, 1.f);
	const float aniso = clamp(Texture_GetFloatValue(material->openpbr.specAnisotropyTexIndex, hitPoint TEXTURES_PARAM), 0.f, 1.f);
	const float alpha = Sqr(r);
	p->specAlphaX = fmax(OPBR_MIN_ALPHA, alpha * sqrt(2.f / (1.f + Sqr(1.f - aniso))));
	p->specAlphaY = fmax(OPBR_MIN_ALPHA, (1.f - aniso) * p->specAlphaX);
	p->specIor = fmax(1.0001f, Texture_GetFloatValue(material->openpbr.specIorTexIndex, hitPoint TEXTURES_PARAM));

	p->sssWeight = clamp(Texture_GetFloatValue(material->openpbr.sssWeightTexIndex, hitPoint TEXTURES_PARAM), 0.f, 1.f);
	p->sssColor = Spectrum_Clamp(Texture_GetSpectrumValue(material->openpbr.sssColorTexIndex, hitPoint TEXTURES_PARAM));

	p->coatWeight = clamp(Texture_GetFloatValue(material->openpbr.coatWeightTexIndex, hitPoint TEXTURES_PARAM), 0.f, 1.f);
	p->coatColor = Spectrum_Clamp(Texture_GetSpectrumValue(material->openpbr.coatColorTexIndex, hitPoint TEXTURES_PARAM));
	p->coatAlpha = fmax(OPBR_MIN_ALPHA, Sqr(clamp(Texture_GetFloatValue(material->openpbr.coatRoughnessTexIndex, hitPoint TEXTURES_PARAM), 0.f, 1.f)));
	p->coatIor = fmax(1.0001f, Texture_GetFloatValue(material->openpbr.coatIorTexIndex, hitPoint TEXTURES_PARAM));
	p->coatDarkening = clamp(Texture_GetFloatValue(material->openpbr.coatDarkeningTexIndex, hitPoint TEXTURES_PARAM), 0.f, 1.f);

	p->fuzzWeight = clamp(Texture_GetFloatValue(material->openpbr.fuzzWeightTexIndex, hitPoint TEXTURES_PARAM), 0.f, 1.f);
	p->fuzzColor = Spectrum_Clamp(Texture_GetSpectrumValue(material->openpbr.fuzzColorTexIndex, hitPoint TEXTURES_PARAM));
	p->fuzzRoughness = clamp(Texture_GetFloatValue(material->openpbr.fuzzRoughnessTexIndex, hitPoint TEXTURES_PARAM), 0.f, 1.f);

	p->thinWalled = material->openpbr.thinWalled;

	// Derived values (CPU: ComputeDerived)
	p->coatEta = fmax(1.0001f, p->coatIor);

	float eta = Lerp(p->coatWeight, p->specIor, p->specIor / p->coatEta);
	if (eta < 1.f)
		eta = 1.f / eta;
	const float f0 = Sqr((eta - 1.f) / (eta + 1.f));
	const float f0w = clamp(p->specWeight * f0, 0.f, .9999f);
	const float sf0 = sqrt(f0w);
	p->specEta = fmax(1.0001f, (1.f + sf0) / (1.f - sf0));

	float3 metalF0 = p->baseWeight * p->baseColor;
	float3 diffColor = p->baseWeight * p->baseColor;
	float3 sssColor = p->baseWeight * p->sssColor;

	const float darkening = p->coatWeight * p->coatDarkening;
	if (darkening > 0.f) {
		const float k = 1.f - (1.f - OpenPBR_FresnelDielectricAvg(p->coatEta)) / Sqr(p->coatEta);
		metalF0 = OpenPBR_Darken(metalF0, k, darkening);
		diffColor = OpenPBR_Darken(diffColor, k, darkening);
		sssColor = OpenPBR_Darken(sssColor, k, darkening);
	}

	p->metalF0 = Spectrum_Clamp(metalF0);
	if (p->thinWalled) {
		p->diffColor = (1.f - p->sssWeight) * diffColor;
		p->sssReflColor = (.5f * p->sssWeight) * sssColor;
		p->sssTransColor = (.5f * p->sssWeight) * sssColor;
	} else {
		p->diffColor = Lerp3(p->sssWeight, diffColor, sssColor);
		p->sssReflColor = BLACK;
		p->sssTransColor = BLACK;
	}
	p->diffColor = Spectrum_Clamp(p->diffColor);

	const float fuzzMax = fmax(p->fuzzColor.x, fmax(p->fuzzColor.y, p->fuzzColor.z));
	p->fuzzAlbedo = clamp(p->fuzzWeight * .25f * fuzzMax, 0.f, 1.f);
}

OPENCL_FORCE_INLINE void OpenPBR_LobeWeights(const OpenPBRParams *p, const float cosO, float *w) {
	const float coatF = p->coatWeight * OpenPBR_FresnelDielectric(cosO, p->coatEta);
	const float base = (1.f - p->fuzzAlbedo) * (1.f - coatF);
	const float specF = OpenPBR_FresnelDielectric(cosO, p->specEta);

	w[OPBR_LOBE_FUZZ] = p->fuzzAlbedo;
	w[OPBR_LOBE_COAT] = (1.f - p->fuzzAlbedo) * coatF;
	w[OPBR_LOBE_METAL] = base * p->metalness * fmax(.05f, OpenPBR_Lum(OpenPBR_FresnelF82(cosO, p->metalF0, p->specColor)));
	w[OPBR_LOBE_SPEC] = base * (1.f - p->metalness) * specF * fmax(.05f, OpenPBR_Lum(p->specColor));
	const float diffBase = base * (1.f - p->metalness) * (1.f - specF);
	w[OPBR_LOBE_DIFF] = diffBase * OpenPBR_Lum(p->diffColor + p->sssReflColor);
	w[OPBR_LOBE_TRANS] = p->thinWalled ? diffBase * OpenPBR_Lum(p->sssTransColor) : 0.f;

	float sum = 0.f;
	for (uint i = 0; i < OPBR_LOBE_COUNT; ++i)
		sum += w[i];
	if (sum > 0.f) {
		for (uint i = 0; i < OPBR_LOBE_COUNT; ++i)
			w[i] /= sum;
	} else {
		for (uint i = 0; i < OPBR_LOBE_COUNT; ++i)
			w[i] = 0.f;
		w[OPBR_LOBE_DIFF] = 1.f;
	}
}

// BSDF value f (without the cosine), wo above the surface. Returns the
// diffuse, glossy and transmitted parts separately
OPENCL_FORCE_INLINE void OpenPBR_EvalF(const OpenPBRParams *p, const float3 wi, const float3 wo,
		float3 *fDiffuse, float3 *fGlossy, float3 *fTransmit) {
	*fDiffuse = BLACK;
	*fGlossy = BLACK;
	*fTransmit = BLACK;

	const float cosO = wo.z;
	if (cosO <= 0.f)
		return;

	const float coatFo = p->coatWeight * OpenPBR_FresnelDielectric(cosO, p->coatEta);
	const float3 coatTint = Lerp3(p->coatWeight, WHITE, p->coatColor);
	const float specFo = OpenPBR_FresnelDielectric(cosO, p->specEta);

	if (wi.z > 0.f) {
		const float cosI = wi.z;
		const float coatFi = p->coatWeight * OpenPBR_FresnelDielectric(cosI, p->coatEta);
		const float3 baseScale = (1.f - p->fuzzAlbedo) * (1.f - coatFo) * (1.f - coatFi) * coatTint;

		const float3 h = normalize(wi + wo);
		const float cosH = dot(wo, h);

		// Fuzz
		if (p->fuzzWeight > 0.f) {
			const float v = 1.f / (4.f * (cosI + cosO - cosI * cosO));
			*fGlossy += (p->fuzzWeight * OpenPBR_Charlie_D(h, p->fuzzRoughness) * v) * p->fuzzColor;
		}

		// Coat
		if (p->coatWeight > 0.f) {
			const float D = OpenPBR_GGX_D(h, p->coatAlpha, p->coatAlpha);
			const float G = OpenPBR_GGX_G2(wi, wo, p->coatAlpha, p->coatAlpha);
			const float c = (1.f - p->fuzzAlbedo) * p->coatWeight *
					OpenPBR_FresnelDielectric(cosH, p->coatEta) * D * G / (4.f * cosI * cosO);
			*fGlossy += MAKE_FLOAT3(c, c, c);
		}

		const float D = OpenPBR_GGX_D(h, p->specAlphaX, p->specAlphaY);
		const float G = OpenPBR_GGX_G2(wi, wo, p->specAlphaX, p->specAlphaY);
		const float mf = D * G / (4.f * cosI * cosO);

		if (p->metalness > 0.f)
			*fGlossy += baseScale * (p->metalness * mf) * OpenPBR_FresnelF82(cosH, p->metalF0, p->specColor);

		if (p->metalness < 1.f) {
			const float dielectric = 1.f - p->metalness;
			*fGlossy += baseScale * (dielectric * mf * OpenPBR_FresnelDielectric(cosH, p->specEta)) * p->specColor;

			// Oren-Nayar diffuse (Fujii's qualitative model)
			const float sigma = p->diffuseRoughness;
			const float A = 1.f / (1.f + (.5f * M_PI_F - 2.f / 3.f) * sigma);
			const float B = sigma * A;
			const float s = dot(wi, wo) - cosI * cosO;
			const float t = (s > 0.f) ? fmax(cosI, cosO) : 1.f;
			const float on = M_1_PI_F * (A + B * s / t);

			*fDiffuse += baseScale * (dielectric * (1.f - specFo) * on) * p->diffColor;
			*fDiffuse += baseScale * (dielectric * (1.f - specFo) * M_1_PI_F) * p->sssReflColor;
		}
	} else if (p->thinWalled && (p->metalness < 1.f)) {
		const float cosI = -wi.z;
		const float coatFi = p->coatWeight * OpenPBR_FresnelDielectric(cosI, p->coatEta);
		const float3 baseScale = (1.f - p->fuzzAlbedo) * (1.f - coatFo) * (1.f - coatFi) * coatTint;
		*fTransmit = baseScale * ((1.f - p->metalness) * (1.f - specFo) * M_1_PI_F) * p->sssTransColor;
	}
}

OPENCL_FORCE_INLINE float OpenPBR_EvalPdf(const OpenPBRParams *p, const float3 wi, const float3 wo) {
	if (wo.z <= 0.f)
		return 0.f;

	float w[OPBR_LOBE_COUNT];
	OpenPBR_LobeWeights(p, wo.z, w);

	if (wi.z > 0.f) {
		const float3 h = normalize(wi + wo);
		float pdf = w[OPBR_LOBE_DIFF] * wi.z * M_1_PI_F;
		pdf += w[OPBR_LOBE_FUZZ] * wi.z * M_1_PI_F;
		if (w[OPBR_LOBE_COAT] > 0.f)
			pdf += w[OPBR_LOBE_COAT] * OpenPBR_GGX_ReflPdf(wo, h, p->coatAlpha, p->coatAlpha);
		if (w[OPBR_LOBE_METAL] + w[OPBR_LOBE_SPEC] > 0.f)
			pdf += (w[OPBR_LOBE_METAL] + w[OPBR_LOBE_SPEC]) * OpenPBR_GGX_ReflPdf(wo, h, p->specAlphaX, p->specAlphaY);
		return pdf;
	} else
		return w[OPBR_LOBE_TRANS] * (-wi.z) * M_1_PI_F;
}

//------------------------------------------------------------------------------

OPENCL_FORCE_INLINE void OpenPBRMaterial_Albedo(__global const Material* restrict material,
		__global const HitPoint *hitPoint,
		__global float *evalStack, uint *evalStackOffset
		MATERIALS_PARAM_DECL) {
	OpenPBRParams p;
	OpenPBR_GetParams(material, hitPoint, &p MATERIALS_PARAM);

	const float3 dielectricAlbedo = p.diffColor + p.sssReflColor + p.sssTransColor;
	const float3 albedo = Spectrum_Clamp(Lerp3(p.metalness, dielectricAlbedo, p.metalF0));

	EvalStack_PushFloat3(albedo);
}

OPENCL_FORCE_INLINE void OpenPBRMaterial_GetInteriorVolume(__global const Material* restrict material,
		__global const HitPoint *hitPoint,
		__global float *evalStack, uint *evalStackOffset
		MATERIALS_PARAM_DECL) {
	DefaultMaterial_GetInteriorVolume(material, hitPoint, evalStack, evalStackOffset MATERIALS_PARAM);
}

OPENCL_FORCE_INLINE void OpenPBRMaterial_GetExteriorVolume(__global const Material* restrict material,
		__global const HitPoint *hitPoint,
		__global float *evalStack, uint *evalStackOffset
		MATERIALS_PARAM_DECL) {
	DefaultMaterial_GetExteriorVolume(material, hitPoint, evalStack, evalStackOffset MATERIALS_PARAM);
}

OPENCL_FORCE_INLINE void OpenPBRMaterial_GetPassThroughTransparency(__global const Material* restrict material,
		__global const HitPoint *hitPoint,
		__global float *evalStack, uint *evalStackOffset
		MATERIALS_PARAM_DECL) {
	DefaultMaterial_GetPassThroughTransparency(material, hitPoint, evalStack, evalStackOffset MATERIALS_PARAM);
}

OPENCL_FORCE_INLINE void OpenPBRMaterial_GetEmittedRadiance(__global const Material* restrict material,
		__global const HitPoint *hitPoint,
		__global float *evalStack, uint *evalStackOffset
		MATERIALS_PARAM_DECL) {
	DefaultMaterial_GetEmittedRadiance(material, hitPoint, evalStack, evalStackOffset MATERIALS_PARAM);
}

OPENCL_FORCE_INLINE void OpenPBRMaterial_Evaluate(__global const Material* restrict material,
		__global const HitPoint *hitPoint,
		__global float *evalStack, uint *evalStackOffset
		MATERIALS_PARAM_DECL) {
	float3 lightDir, eyeDir;
	EvalStack_PopFloat3(eyeDir);
	EvalStack_PopFloat3(lightDir);

	// Work in the hemisphere of the eye direction (the material is two sided)
	const float side = (eyeDir.z < 0.f) ? -1.f : 1.f;
	const float3 wo = MAKE_FLOAT3(eyeDir.x, eyeDir.y, side * eyeDir.z);
	const float3 wi = MAKE_FLOAT3(lightDir.x, lightDir.y, side * lightDir.z);

	if ((fabs(wo.z) < DEFAULT_COS_EPSILON_STATIC) || (fabs(wi.z) < DEFAULT_COS_EPSILON_STATIC)) {
		MATERIAL_EVALUATE_RETURN_BLACK;
	}
	if ((wi.z < 0.f) && !material->openpbr.thinWalled) {
		MATERIAL_EVALUATE_RETURN_BLACK;
	}

	OpenPBRParams p;
	OpenPBR_GetParams(material, hitPoint, &p MATERIALS_PARAM);

	float3 fDiffuse, fGlossy, fTransmit;
	OpenPBR_EvalF(&p, wi, wo, &fDiffuse, &fGlossy, &fTransmit);

	BSDFEvent event;
	if (wi.z < 0.f)
		event = DIFFUSE | TRANSMIT;
	else
		event = (Spectrum_Filter(fGlossy) > Spectrum_Filter(fDiffuse)) ? (GLOSSY | REFLECT) : (DIFFUSE | REFLECT);

	const float directPdfW = OpenPBR_EvalPdf(&p, wi, wo);
	const float3 result = (fDiffuse + fGlossy + fTransmit) * fabs(wi.z);

	if (Spectrum_IsBlack(result)) {
		MATERIAL_EVALUATE_RETURN_BLACK;
	}

	EvalStack_PushFloat3(result);
	EvalStack_PushBSDFEvent(event);
	EvalStack_PushFloat(directPdfW);
}

OPENCL_FORCE_INLINE void OpenPBRMaterial_Sample(__global const Material* restrict material,
		__global const HitPoint *hitPoint,
		__global float *evalStack, uint *evalStackOffset
		MATERIALS_PARAM_DECL) {
	float u0, u1, passThroughEvent;
	EvalStack_PopFloat(passThroughEvent);
	EvalStack_PopFloat(u1);
	EvalStack_PopFloat(u0);
	float3 fixedDir;
	EvalStack_PopFloat3(fixedDir);

	if (fabs(fixedDir.z) < DEFAULT_COS_EPSILON_STATIC) {
		MATERIAL_SAMPLE_RETURN_BLACK;
	}

	OpenPBRParams p;
	OpenPBR_GetParams(material, hitPoint, &p MATERIALS_PARAM);

	const float side = (fixedDir.z < 0.f) ? -1.f : 1.f;
	const float3 wo = MAKE_FLOAT3(fixedDir.x, fixedDir.y, side * fixedDir.z);

	float w[OPBR_LOBE_COUNT];
	OpenPBR_LobeWeights(&p, wo.z, w);

	// Select a lobe
	float acc = 0.f;
	uint lobe = OPBR_LOBE_DIFF;
	for (uint i = 0; i < OPBR_LOBE_COUNT; ++i) {
		acc += w[i];
		if ((passThroughEvent < acc) && (w[i] > 0.f)) {
			lobe = i;
			break;
		}
	}

	float3 wi;
	if (lobe == OPBR_LOBE_COAT) {
		const float3 h = OpenPBR_GGX_SampleVNDF(wo, p.coatAlpha, p.coatAlpha, u0, u1);
		wi = 2.f * dot(wo, h) * h - wo;
	} else if ((lobe == OPBR_LOBE_METAL) || (lobe == OPBR_LOBE_SPEC)) {
		const float3 h = OpenPBR_GGX_SampleVNDF(wo, p.specAlphaX, p.specAlphaY, u0, u1);
		wi = 2.f * dot(wo, h) * h - wo;
	} else if (lobe == OPBR_LOBE_TRANS) {
		wi = CosineSampleHemisphere(u0, u1);
		wi.z = -wi.z;
	} else
		wi = CosineSampleHemisphere(u0, u1);

	if (fabs(wi.z) < DEFAULT_COS_EPSILON_STATIC) {
		MATERIAL_SAMPLE_RETURN_BLACK;
	}
	if ((wi.z < 0.f) && (lobe != OPBR_LOBE_TRANS)) {
		MATERIAL_SAMPLE_RETURN_BLACK;
	}

	const float pdfW = OpenPBR_EvalPdf(&p, wi, wo);
	if (pdfW <= 0.f) {
		MATERIAL_SAMPLE_RETURN_BLACK;
	}

	float3 fDiffuse, fGlossy, fTransmit;
	OpenPBR_EvalF(&p, wi, wo, &fDiffuse, &fGlossy, &fTransmit);

	BSDFEvent event;
	if (lobe == OPBR_LOBE_TRANS)
		event = DIFFUSE | TRANSMIT;
	else if (lobe == OPBR_LOBE_DIFF)
		event = DIFFUSE | REFLECT;
	else
		event = GLOSSY | REFLECT;

	const float3 sampledDir = MAKE_FLOAT3(wi.x, wi.y, side * wi.z);
	// Evaluate() habit: f * |cos(light direction)| / pdf
	const float3 result = (fDiffuse + fGlossy + fTransmit) * (fabs(wi.z) / pdfW);

	EvalStack_PushFloat3(result);
	EvalStack_PushFloat3(sampledDir);
	EvalStack_PushFloat(pdfW);
	EvalStack_PushBSDFEvent(event);
}

//------------------------------------------------------------------------------
// Material specific EvalOp
//------------------------------------------------------------------------------

OPENCL_FORCE_NOT_INLINE void OpenPBRMaterial_EvalOp(
		__global const Material* restrict material,
		const MaterialEvalOpType evalType,
		__global float *evalStack,
		uint *evalStackOffset,
		__global const HitPoint *hitPoint
		MATERIALS_PARAM_DECL) {
	switch (evalType) {
		case EVAL_ALBEDO:
			OpenPBRMaterial_Albedo(material, hitPoint, evalStack, evalStackOffset MATERIALS_PARAM);
			break;
		case EVAL_GET_INTERIOR_VOLUME:
			OpenPBRMaterial_GetInteriorVolume(material, hitPoint, evalStack, evalStackOffset MATERIALS_PARAM);
			break;
		case EVAL_GET_EXTERIOR_VOLUME:
			OpenPBRMaterial_GetExteriorVolume(material, hitPoint, evalStack, evalStackOffset MATERIALS_PARAM);
			break;
		case EVAL_GET_EMITTED_RADIANCE:
			OpenPBRMaterial_GetEmittedRadiance(material, hitPoint, evalStack, evalStackOffset MATERIALS_PARAM);
			break;
		case EVAL_GET_PASS_TROUGH_TRANSPARENCY:
			OpenPBRMaterial_GetPassThroughTransparency(material, hitPoint, evalStack, evalStackOffset MATERIALS_PARAM);
			break;
		case EVAL_EVALUATE:
			OpenPBRMaterial_Evaluate(material, hitPoint, evalStack, evalStackOffset MATERIALS_PARAM);
			break;
		case EVAL_SAMPLE:
			OpenPBRMaterial_Sample(material, hitPoint, evalStack, evalStackOffset MATERIALS_PARAM);
			break;
		default:
			// Something wrong here
			break;
	}
}
// vim: autoindent noexpandtab tabstop=4 shiftwidth=4
