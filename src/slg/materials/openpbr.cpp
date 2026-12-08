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

#include "slg/materials/openpbr.h"
#include "luxrays/utils/mc.h"

using namespace std;
using namespace luxrays;
using namespace slg;

//------------------------------------------------------------------------------
// Helpers (local shading frame: z = normal, both directions above the surface)
//------------------------------------------------------------------------------

namespace {

constexpr float MIN_ALPHA = 1e-3f;

inline float OpbrLum(const Spectrum &s) {
	return .2126f * s.c[0] + .7152f * s.c[1] + .0722f * s.c[2];
}

inline float Sqr(const float x) { return x * x; }

// GGX (anisotropic)
inline float GGX_D(const Vector &h, const float ax, const float ay) {
	if (h.z <= 0.f)
		return 0.f;
	const float e = Sqr(h.x / ax) + Sqr(h.y / ay) + Sqr(h.z);
	return 1.f / (M_PI * ax * ay * e * e);
}

inline float GGX_Lambda(const Vector &w, const float ax, const float ay) {
	const float z2 = Sqr(w.z);
	if (z2 <= 0.f)
		return 0.f;
	const float a2t2 = (Sqr(ax * w.x) + Sqr(ay * w.y)) / z2;
	return .5f * (-1.f + sqrtf(1.f + a2t2));
}

inline float GGX_G1(const Vector &w, const float ax, const float ay) {
	return 1.f / (1.f + GGX_Lambda(w, ax, ay));
}

inline float GGX_G2(const Vector &wi, const Vector &wo, const float ax, const float ay) {
	return 1.f / (1.f + GGX_Lambda(wi, ax, ay) + GGX_Lambda(wo, ax, ay));
}

// Heitz 2018, sampling the distribution of visible normals
Vector GGX_SampleVNDF(const Vector &wo, const float ax, const float ay,
		const float u0, const float u1) {
	const Vector vh = Normalize(Vector(ax * wo.x, ay * wo.y, wo.z));
	const float lensq = Sqr(vh.x) + Sqr(vh.y);
	const Vector t1 = (lensq > 0.f) ? Vector(-vh.y, vh.x, 0.f) / sqrtf(lensq) : Vector(1.f, 0.f, 0.f);
	const Vector t2 = Cross(vh, t1);
	const float r = sqrtf(u0);
	const float phi = 2.f * M_PI * u1;
	const float p1 = r * cosf(phi);
	float p2 = r * sinf(phi);
	const float s = .5f * (1.f + vh.z);
	p2 = (1.f - s) * sqrtf(Max(0.f, 1.f - Sqr(p1))) + s * p2;
	const Vector nh = p1 * t1 + p2 * t2 + sqrtf(Max(0.f, 1.f - Sqr(p1) - Sqr(p2))) * vh;
	return Normalize(Vector(ax * nh.x, ay * nh.y, Max(1e-6f, nh.z)));
}

// Pdf of a reflected direction sampled with the VNDF
inline float GGX_ReflPdf(const Vector &wo, const Vector &h, const float ax, const float ay) {
	if (wo.z <= 0.f)
		return 0.f;
	return GGX_G1(wo, ax, ay) * GGX_D(h, ax, ay) / (4.f * wo.z);
}

// Unpolarized Fresnel reflectance of a dielectric, eta = n_inside / n_outside
float FresnelDielectric(float cosI, float eta) {
	cosI = Clamp(cosI, -1.f, 1.f);
	if (cosI < 0.f) {
		eta = 1.f / eta;
		cosI = -cosI;
	}
	const float sin2T = (1.f - Sqr(cosI)) / Sqr(eta);
	if (sin2T >= 1.f)
		return 1.f;
	const float cosT = sqrtf(Max(0.f, 1.f - sin2T));
	const float rs = (cosI - eta * cosT) / (cosI + eta * cosT);
	const float rp = (eta * cosI - cosT) / (eta * cosI + cosT);
	return .5f * (Sqr(rs) + Sqr(rp));
}

// d'Eon's fit of the hemispherical average of the dielectric Fresnel
inline float FresnelDielectricAvg(const float eta) {
	return (eta - 1.f) / (4.08567f + 1.00071f * eta);
}

// F82 tint metal Fresnel (Kutz 2021, as in OpenPBR)
Spectrum FresnelF82(const float cosI, const Spectrum &f0, const Spectrum &tint) {
	const float mu = Clamp(cosI, 0.f, 1.f);
	const float muBar = 1.f / 7.f;
	const float denom = muBar * powf(1.f - muBar, 6.f);
	const Spectrum fSchlickBar = f0 + (Spectrum(1.f) - f0) * powf(1.f - muBar, 5.f);
	const Spectrum a = fSchlickBar * (Spectrum(1.f) - tint) / denom;
	const Spectrum fSchlick = f0 + (Spectrum(1.f) - f0) * powf(1.f - mu, 5.f);
	return (fSchlick - a * (mu * powf(1.f - mu, 6.f))).Clamp(0.f, 1.f);
}

// Charlie sheen distribution (Estevez, Kulla 2017)
inline float Charlie_D(const Vector &h, const float r) {
	const float invR = 1.f / Max(r, .07f);
	const float sin2 = Max(0.f, 1.f - Sqr(h.z));
	return (2.f + invR) * powf(sin2, .5f * invR) * (.5f * INV_PI);
}

// Lobe selection weights
enum Lobe { LOBE_FUZZ, LOBE_COAT, LOBE_METAL, LOBE_SPEC, LOBE_DIFF, LOBE_TRANS, LOBE_COUNT };

struct Derived {
	float specEta, coatEta;
	Spectrum metalF0, diffColor, sssReflColor, sssTransColor;
	float fuzzAlbedo;
};

Derived ComputeDerived(const OpenPBRMaterial::Params &p) {
	Derived d;

	d.coatEta = Max(1.0001f, p.coatIor);

	// The base specular IOR is relative to the coat when coated
	float eta = Lerp(p.coatWeight, p.specIor, p.specIor / d.coatEta);
	if (eta < 1.f)
		eta = 1.f / eta;
	// specular_weight scales F0, the IOR is adjusted accordingly
	const float f0 = Sqr((eta - 1.f) / (eta + 1.f));
	const float f0w = Clamp(p.specWeight * f0, 0.f, .9999f);
	const float sf0 = sqrtf(f0w);
	d.specEta = Max(1.0001f, (1.f + sf0) / (1.f - sf0));

	Spectrum metalF0 = p.baseWeight * p.baseColor;
	Spectrum diffColor = p.baseWeight * p.baseColor;
	Spectrum sssColor = p.baseWeight * p.sssColor;

	// Coat darkening: light bouncing inside the coat is absorbed by the base
	const float darkening = p.coatWeight * p.coatDarkening;
	if (darkening > 0.f) {
		const float k = 1.f - (1.f - FresnelDielectricAvg(d.coatEta)) / Sqr(d.coatEta);
		auto darken = [&](const Spectrum &c) {
			Spectrum r;
			for (u_int i = 0; i < 3; ++i)
				r.c[i] = c.c[i] * (1.f - k) / Max(1e-4f, 1.f - c.c[i] * k);
			return Lerp<Spectrum>(darkening, c, r);
		};
		metalF0 = darken(metalF0);
		diffColor = darken(diffColor);
		sssColor = darken(sssColor);
	}

	d.metalF0 = metalF0.Clamp(0.f, 1.f);
	if (p.thinWalled) {
		// Thin wall subsurface = diffuse translucency, half reflected, half transmitted
		d.diffColor = (1.f - p.sssWeight) * diffColor;
		d.sssReflColor = (.5f * p.sssWeight) * sssColor;
		d.sssTransColor = (.5f * p.sssWeight) * sssColor;
	} else {
		// Volumetric subsurface is not supported yet: approximated by a diffuse lobe
		d.diffColor = Lerp<Spectrum>(p.sssWeight, diffColor, sssColor);
		d.sssReflColor = Spectrum();
		d.sssTransColor = Spectrum();
	}
	d.diffColor = d.diffColor.Clamp(0.f, 1.f);

	// Rough approximation of the sheen albedo
	d.fuzzAlbedo = Clamp(p.fuzzWeight * .25f * p.fuzzColor.Max(), 0.f, 1.f);

	return d;
}

void LobeWeights(const OpenPBRMaterial::Params &p, const Derived &d,
		const float cosO, float w[LOBE_COUNT]) {
	const float coatF = p.coatWeight * FresnelDielectric(cosO, d.coatEta);
	const float base = (1.f - d.fuzzAlbedo) * (1.f - coatF);
	const float specF = FresnelDielectric(cosO, d.specEta);

	w[LOBE_FUZZ] = d.fuzzAlbedo;
	w[LOBE_COAT] = (1.f - d.fuzzAlbedo) * coatF;
	w[LOBE_METAL] = base * p.metalness * Max(.05f, OpbrLum(FresnelF82(cosO, d.metalF0, p.specColor)));
	w[LOBE_SPEC] = base * (1.f - p.metalness) * specF * Max(.05f, OpbrLum(p.specColor));
	const float diffBase = base * (1.f - p.metalness) * (1.f - specF);
	w[LOBE_DIFF] = diffBase * OpbrLum(d.diffColor + d.sssReflColor);
	w[LOBE_TRANS] = p.thinWalled ? diffBase * OpbrLum(d.sssTransColor) : 0.f;

	float sum = 0.f;
	for (u_int i = 0; i < LOBE_COUNT; ++i)
		sum += w[i];
	if (sum > 0.f) {
		for (u_int i = 0; i < LOBE_COUNT; ++i)
			w[i] /= sum;
	} else {
		for (u_int i = 0; i < LOBE_COUNT; ++i)
			w[i] = 0.f;
		w[LOBE_DIFF] = 1.f;
	}
}

// BSDF value f (without the cosine) for wi (light) and wo (eye), both given in
// the frame where wo is above the surface. Returns the diffuse and glossy
// parts separately in order to classify the event.
void EvalF(const OpenPBRMaterial::Params &p, const Derived &d,
		const Vector &wi, const Vector &wo,
		Spectrum &fDiffuse, Spectrum &fGlossy, Spectrum &fTransmit) {
	fDiffuse = Spectrum();
	fGlossy = Spectrum();
	fTransmit = Spectrum();

	const float cosO = wo.z;
	if (cosO <= 0.f)
		return;

	// Attenuation of the layers below fuzz and coat
	const float coatFo = p.coatWeight * FresnelDielectric(cosO, d.coatEta);
	const Spectrum coatTint = Lerp<Spectrum>(p.coatWeight, Spectrum(1.f), p.coatColor);
	const float specFo = FresnelDielectric(cosO, d.specEta);

	if (wi.z > 0.f) {
		// Reflection
		const float cosI = wi.z;
		const float coatFi = p.coatWeight * FresnelDielectric(cosI, d.coatEta);
		const Spectrum baseScale = (1.f - d.fuzzAlbedo) * (1.f - coatFo) * (1.f - coatFi) * coatTint;

		const Vector h = Normalize(wi + wo);
		const float cosH = Dot(wo, h);

		// Fuzz
		if (p.fuzzWeight > 0.f) {
			const float v = 1.f / (4.f * (cosI + cosO - cosI * cosO));
			fGlossy += (p.fuzzWeight * Charlie_D(h, p.fuzzRoughness) * v) * p.fuzzColor;
		}

		// Coat
		if (p.coatWeight > 0.f) {
			const float D = GGX_D(h, p.coatAlpha, p.coatAlpha);
			const float G = GGX_G2(wi, wo, p.coatAlpha, p.coatAlpha);
			fGlossy += Spectrum((1.f - d.fuzzAlbedo) * p.coatWeight *
					FresnelDielectric(cosH, d.coatEta) * D * G / (4.f * cosI * cosO));
		}

		// Metal and dielectric specular share the base specular roughness
		const float D = GGX_D(h, p.specAlphaX, p.specAlphaY);
		const float G = GGX_G2(wi, wo, p.specAlphaX, p.specAlphaY);
		const float mf = D * G / (4.f * cosI * cosO);

		if (p.metalness > 0.f)
			fGlossy += baseScale * (p.metalness * mf) * FresnelF82(cosH, d.metalF0, p.specColor);

		if (p.metalness < 1.f) {
			const float dielectric = 1.f - p.metalness;
			fGlossy += baseScale * (dielectric * mf * FresnelDielectric(cosH, d.specEta)) * p.specColor;

			// Oren-Nayar diffuse (Fujii's qualitative model)
			const float sigma = p.diffuseRoughness;
			const float A = 1.f / (1.f + (.5f * M_PI - 2.f / 3.f) * sigma);
			const float B = sigma * A;
			const float s = Dot(wi, wo) - cosI * cosO;
			const float t = (s > 0.f) ? Max(cosI, cosO) : 1.f;
			const float on = INV_PI * (A + B * s / t);

			// The diffuse layer is scaled by the energy not reflected by the specular layer
			fDiffuse += baseScale * (dielectric * (1.f - specFo) * on) * d.diffColor;
			fDiffuse += baseScale * (dielectric * (1.f - specFo) * INV_PI) * d.sssReflColor;
		}
	} else if (p.thinWalled && (p.metalness < 1.f)) {
		// Diffuse translucency through a thin wall
		const float cosI = -wi.z;
		const float coatFi = p.coatWeight * FresnelDielectric(cosI, d.coatEta);
		const Spectrum baseScale = (1.f - d.fuzzAlbedo) * (1.f - coatFo) * (1.f - coatFi) * coatTint;
		fTransmit = baseScale * ((1.f - p.metalness) * (1.f - specFo) * INV_PI) * d.sssTransColor;
	}
}

// Pdf of sampling wi given wo (wo above the surface)
float EvalPdf(const OpenPBRMaterial::Params &p, const Derived &d,
		const Vector &wi, const Vector &wo) {
	if (wo.z <= 0.f)
		return 0.f;

	float w[LOBE_COUNT];
	LobeWeights(p, d, wo.z, w);

	if (wi.z > 0.f) {
		const Vector h = Normalize(wi + wo);
		float pdf = w[LOBE_DIFF] * wi.z * INV_PI;
		pdf += w[LOBE_FUZZ] * wi.z * INV_PI;	// fuzz is sampled with a cosine distribution
		if (w[LOBE_COAT] > 0.f)
			pdf += w[LOBE_COAT] * GGX_ReflPdf(wo, h, p.coatAlpha, p.coatAlpha);
		if (w[LOBE_METAL] + w[LOBE_SPEC] > 0.f)
			pdf += (w[LOBE_METAL] + w[LOBE_SPEC]) * GGX_ReflPdf(wo, h, p.specAlphaX, p.specAlphaY);
		return pdf;
	} else
		return w[LOBE_TRANS] * (-wi.z) * INV_PI;
}

}

//------------------------------------------------------------------------------
// OpenPBR material
//------------------------------------------------------------------------------

OpenPBRMaterial::OpenPBRMaterial(TextureConstPtr frontTransp, TextureConstPtr backTransp,
		TextureConstPtr emitted, TextureConstPtr bump,
		TextureConstPtr baseWeight, TextureConstPtr baseColor,
		TextureConstPtr baseMetalness, TextureConstPtr baseDiffuseRoughness,
		TextureConstPtr specWeight, TextureConstPtr specColor,
		TextureConstPtr specRoughness, TextureConstPtr specAnisotropy,
		TextureConstPtr specIor,
		TextureConstPtr sssWeight, TextureConstPtr sssColor,
		TextureConstPtr coatWeight, TextureConstPtr coatColor,
		TextureConstPtr coatRoughness, TextureConstPtr coatIor,
		TextureConstPtr coatDarkening,
		TextureConstPtr fuzzWeight, TextureConstPtr fuzzColor,
		TextureConstPtr fuzzRoughness,
		const bool thinWalled) :
		Material(frontTransp, backTransp, emitted, bump),
		BaseWeight(baseWeight), BaseColor(baseColor), BaseMetalness(baseMetalness),
		BaseDiffuseRoughness(baseDiffuseRoughness),
		SpecularWeight(specWeight), SpecularColor(specColor),
		SpecularRoughness(specRoughness), SpecularAnisotropy(specAnisotropy),
		SpecularIor(specIor),
		SubsurfaceWeight(sssWeight), SubsurfaceColor(sssColor),
		CoatWeight(coatWeight), CoatColor(coatColor), CoatRoughness(coatRoughness),
		CoatIor(coatIor), CoatDarkening(coatDarkening),
		FuzzWeight(fuzzWeight), FuzzColor(fuzzColor), FuzzRoughness(fuzzRoughness),
		thinWalled(thinWalled) {
	// Same rule as Disney: only mostly metallic or coated materials are glossy
	if ((BaseMetalness->Filter() >= .5f) || (CoatWeight->Filter() >= .5f)) {
		const float g = ComputeGlossiness(SpecularRoughness);
		glossiness = (g > 0.f) ? sqrtf(g) : 0.f;
	} else
		glossiness = 1.f;
}

void OpenPBRMaterial::EvaluateParams(const HitPoint &hitPoint, Params &p) const {
	p.baseWeight = Max(0.f, BaseWeight->GetFloatValue(hitPoint));
	p.baseColor = BaseColor->GetSpectrumValue(hitPoint).Clamp(0.f, 1.f);
	p.metalness = Clamp(BaseMetalness->GetFloatValue(hitPoint), 0.f, 1.f);
	p.diffuseRoughness = Clamp(BaseDiffuseRoughness->GetFloatValue(hitPoint), 0.f, 1.f);

	p.specWeight = Max(0.f, SpecularWeight->GetFloatValue(hitPoint));
	p.specColor = SpecularColor->GetSpectrumValue(hitPoint).Clamp(0.f, 1.f);
	const float r = Clamp(SpecularRoughness->GetFloatValue(hitPoint), 0.f, 1.f);
	const float aniso = Clamp(SpecularAnisotropy->GetFloatValue(hitPoint), 0.f, 1.f);
	// OpenPBR roughness/anisotropy to GGX alphas
	const float alpha = Sqr(r);
	p.specAlphaX = Max(MIN_ALPHA, alpha * sqrtf(2.f / (1.f + Sqr(1.f - aniso))));
	p.specAlphaY = Max(MIN_ALPHA, (1.f - aniso) * p.specAlphaX);
	p.specIor = Max(1.0001f, SpecularIor->GetFloatValue(hitPoint));

	p.sssWeight = Clamp(SubsurfaceWeight->GetFloatValue(hitPoint), 0.f, 1.f);
	p.sssColor = SubsurfaceColor->GetSpectrumValue(hitPoint).Clamp(0.f, 1.f);

	p.coatWeight = Clamp(CoatWeight->GetFloatValue(hitPoint), 0.f, 1.f);
	p.coatColor = CoatColor->GetSpectrumValue(hitPoint).Clamp(0.f, 1.f);
	p.coatAlpha = Max(MIN_ALPHA, Sqr(Clamp(CoatRoughness->GetFloatValue(hitPoint), 0.f, 1.f)));
	p.coatIor = Max(1.0001f, CoatIor->GetFloatValue(hitPoint));
	p.coatDarkening = Clamp(CoatDarkening->GetFloatValue(hitPoint), 0.f, 1.f);

	p.fuzzWeight = Clamp(FuzzWeight->GetFloatValue(hitPoint), 0.f, 1.f);
	p.fuzzColor = FuzzColor->GetSpectrumValue(hitPoint).Clamp(0.f, 1.f);
	p.fuzzRoughness = Clamp(FuzzRoughness->GetFloatValue(hitPoint), 0.f, 1.f);

	p.thinWalled = thinWalled;
}

Spectrum OpenPBRMaterial::Albedo(const HitPoint &hitPoint) const {
	Params p;
	EvaluateParams(hitPoint, p);
	const Derived d = ComputeDerived(p);

	const Spectrum dielectricAlbedo = d.diffColor + d.sssReflColor + d.sssTransColor;
	return Lerp<Spectrum>(p.metalness, dielectricAlbedo, d.metalF0).Clamp(0.f, 1.f);
}

Spectrum OpenPBRMaterial::Evaluate(const HitPoint &hitPoint,
		const Vector &localLightDir, const Vector &localEyeDir, BSDFEvent *event,
		float *directPdfW, float *reversePdfW) const {
	// Work in the hemisphere of the eye direction (the material is two sided)
	const float side = (localEyeDir.z < 0.f) ? -1.f : 1.f;
	const Vector wo(localEyeDir.x, localEyeDir.y, side * localEyeDir.z);
	const Vector wi(localLightDir.x, localLightDir.y, side * localLightDir.z);

	if ((fabsf(wo.z) < DEFAULT_COS_EPSILON_STATIC) || (fabsf(wi.z) < DEFAULT_COS_EPSILON_STATIC))
		return Spectrum();
	if ((wi.z < 0.f) && !thinWalled)
		return Spectrum();

	Params p;
	EvaluateParams(hitPoint, p);
	const Derived d = ComputeDerived(p);

	Spectrum fDiffuse, fGlossy, fTransmit;
	EvalF(p, d, wi, wo, fDiffuse, fGlossy, fTransmit);

	if (wi.z < 0.f)
		*event = DIFFUSE | TRANSMIT;
	else
		*event = (fGlossy.Filter() > fDiffuse.Filter()) ? (GLOSSY | REFLECT) : (DIFFUSE | REFLECT);

	// The sampling pdfs: direct = sampling the other direction from the fixed one
	const float pdfLightGivenEye = EvalPdf(p, d, wi, wo);
	// Reverse direction: the light direction becomes the fixed one
	const float sideL = (wi.z < 0.f) ? -1.f : 1.f;
	const Vector woR(wi.x, wi.y, sideL * wi.z);
	const Vector wiR(wo.x, wo.y, sideL * wo.z);
	const float pdfEyeGivenLight = EvalPdf(p, d, wiR, woR);

	if (directPdfW)
		*directPdfW = hitPoint.fromLight ? pdfEyeGivenLight : pdfLightGivenEye;
	if (reversePdfW)
		*reversePdfW = hitPoint.fromLight ? pdfLightGivenEye : pdfEyeGivenLight;

	return (fDiffuse + fGlossy + fTransmit) * fabsf(wi.z);
}

Spectrum OpenPBRMaterial::Sample(const HitPoint &hitPoint,
		const Vector &localFixedDir, Vector *localSampledDir,
		const float u0, const float u1, const float passThroughEvent,
		float *pdfW, BSDFEvent *event) const {
	if (fabsf(localFixedDir.z) < DEFAULT_COS_EPSILON_STATIC)
		return Spectrum();

	Params p;
	EvaluateParams(hitPoint, p);
	const Derived d = ComputeDerived(p);

	const float side = (localFixedDir.z < 0.f) ? -1.f : 1.f;
	const Vector wo(localFixedDir.x, localFixedDir.y, side * localFixedDir.z);

	float w[LOBE_COUNT];
	LobeWeights(p, d, wo.z, w);

	// Select a lobe
	float acc = 0.f;
	u_int lobe = LOBE_DIFF;
	for (u_int i = 0; i < LOBE_COUNT; ++i) {
		acc += w[i];
		if ((passThroughEvent < acc) && (w[i] > 0.f)) {
			lobe = i;
			break;
		}
	}

	Vector wi;
	switch (lobe) {
		case LOBE_COAT: {
			const Vector h = GGX_SampleVNDF(wo, p.coatAlpha, p.coatAlpha, u0, u1);
			wi = 2.f * Dot(wo, h) * h - wo;
			break;
		}
		case LOBE_METAL:
		case LOBE_SPEC: {
			const Vector h = GGX_SampleVNDF(wo, p.specAlphaX, p.specAlphaY, u0, u1);
			wi = 2.f * Dot(wo, h) * h - wo;
			break;
		}
		case LOBE_TRANS:
			wi = CosineSampleHemisphere(u0, u1);
			wi.z = -wi.z;
			break;
		case LOBE_FUZZ:
		case LOBE_DIFF:
		default:
			wi = CosineSampleHemisphere(u0, u1);
			break;
	}

	if (fabsf(wi.z) < DEFAULT_COS_EPSILON_STATIC)
		return Spectrum();
	if ((wi.z < 0.f) && (lobe != LOBE_TRANS))
		return Spectrum();

	const float pdf = EvalPdf(p, d, wi, wo);
	if (pdf <= 0.f)
		return Spectrum();

	// The BSDF is evaluated with the light and eye roles of the current path
	Spectrum fDiffuse, fGlossy, fTransmit;
	if (hitPoint.fromLight) {
		// Fixed = light, sampled = eye: evaluate in the eye hemisphere
		const float sideE = (wi.z < 0.f) ? -1.f : 1.f;
		EvalF(p, d, Vector(wo.x, wo.y, sideE * wo.z), Vector(wi.x, wi.y, sideE * wi.z),
				fDiffuse, fGlossy, fTransmit);
	} else
		EvalF(p, d, wi, wo, fDiffuse, fGlossy, fTransmit);

	switch (lobe) {
		case LOBE_TRANS:
			*event = DIFFUSE | TRANSMIT;
			break;
		case LOBE_DIFF:
			*event = DIFFUSE | REFLECT;
			break;
		default:
			*event = GLOSSY | REFLECT;
			break;
	}

	*localSampledDir = Vector(wi.x, wi.y, side * wi.z);
	*pdfW = pdf;

	// Evaluate() habit: f * |cos(light direction)| / pdf
	const float cosLight = hitPoint.fromLight ? fabsf(wo.z) : fabsf(wi.z);
	return (fDiffuse + fGlossy + fTransmit) * (cosLight / pdf);
}

void OpenPBRMaterial::Pdf(const HitPoint &hitPoint,
		const Vector &localLightDir, const Vector &localEyeDir,
		float *directPdfW, float *reversePdfW) const {
	Params p;
	EvaluateParams(hitPoint, p);
	const Derived d = ComputeDerived(p);

	const float sideE = (localEyeDir.z < 0.f) ? -1.f : 1.f;
	const float pdfLightGivenEye = EvalPdf(p, d,
			Vector(localLightDir.x, localLightDir.y, sideE * localLightDir.z),
			Vector(localEyeDir.x, localEyeDir.y, sideE * localEyeDir.z));
	const float sideL = (localLightDir.z < 0.f) ? -1.f : 1.f;
	const float pdfEyeGivenLight = EvalPdf(p, d,
			Vector(localEyeDir.x, localEyeDir.y, sideL * localEyeDir.z),
			Vector(localLightDir.x, localLightDir.y, sideL * localLightDir.z));

	if (directPdfW)
		*directPdfW = hitPoint.fromLight ? pdfEyeGivenLight : pdfLightGivenEye;
	if (reversePdfW)
		*reversePdfW = hitPoint.fromLight ? pdfLightGivenEye : pdfEyeGivenLight;
}

void OpenPBRMaterial::AddReferencedTextures(std::unordered_set<const Texture *> &referencedTexs) const {
	Material::AddReferencedTextures(referencedTexs);

	for (auto t : { BaseWeight, BaseColor, BaseMetalness, BaseDiffuseRoughness,
			SpecularWeight, SpecularColor, SpecularRoughness, SpecularAnisotropy, SpecularIor,
			SubsurfaceWeight, SubsurfaceColor,
			CoatWeight, CoatColor, CoatRoughness, CoatIor, CoatDarkening,
			FuzzWeight, FuzzColor, FuzzRoughness })
		t->AddReferencedTextures(referencedTexs);
}

void OpenPBRMaterial::UpdateTextureReferences(TextureConstRef oldTex, TextureRef newTex) {
	Material::UpdateTextureReferences(oldTex, newTex);

	for (auto t : { &BaseWeight, &BaseColor, &BaseMetalness, &BaseDiffuseRoughness,
			&SpecularWeight, &SpecularColor, &SpecularRoughness, &SpecularAnisotropy, &SpecularIor,
			&SubsurfaceWeight, &SubsurfaceColor,
			&CoatWeight, &CoatColor, &CoatRoughness, &CoatIor, &CoatDarkening,
			&FuzzWeight, &FuzzColor, &FuzzRoughness }) {
		if (*t == &oldTex)
			*t = &newTex;
	}
}

PropertiesUPtr OpenPBRMaterial::ToProperties(const ImageMapCache &imgMapCache,
		const bool useRealFileName) const {
	auto props = std::make_unique<Properties>();

	const string prefix = "scene.materials." + GetName();
	props->Set(Property(prefix + ".type")("openpbr"));
	props->Set(Property(prefix + ".baseweight")(BaseWeight->GetSDLValue()));
	props->Set(Property(prefix + ".basecolor")(BaseColor->GetSDLValue()));
	props->Set(Property(prefix + ".basemetalness")(BaseMetalness->GetSDLValue()));
	props->Set(Property(prefix + ".basediffuseroughness")(BaseDiffuseRoughness->GetSDLValue()));
	props->Set(Property(prefix + ".specularweight")(SpecularWeight->GetSDLValue()));
	props->Set(Property(prefix + ".specularcolor")(SpecularColor->GetSDLValue()));
	props->Set(Property(prefix + ".specularroughness")(SpecularRoughness->GetSDLValue()));
	props->Set(Property(prefix + ".specularanisotropy")(SpecularAnisotropy->GetSDLValue()));
	props->Set(Property(prefix + ".specularior")(SpecularIor->GetSDLValue()));
	props->Set(Property(prefix + ".subsurfaceweight")(SubsurfaceWeight->GetSDLValue()));
	props->Set(Property(prefix + ".subsurfacecolor")(SubsurfaceColor->GetSDLValue()));
	props->Set(Property(prefix + ".coatweight")(CoatWeight->GetSDLValue()));
	props->Set(Property(prefix + ".coatcolor")(CoatColor->GetSDLValue()));
	props->Set(Property(prefix + ".coatroughness")(CoatRoughness->GetSDLValue()));
	props->Set(Property(prefix + ".coatior")(CoatIor->GetSDLValue()));
	props->Set(Property(prefix + ".coatdarkening")(CoatDarkening->GetSDLValue()));
	props->Set(Property(prefix + ".fuzzweight")(FuzzWeight->GetSDLValue()));
	props->Set(Property(prefix + ".fuzzcolor")(FuzzColor->GetSDLValue()));
	props->Set(Property(prefix + ".fuzzroughness")(FuzzRoughness->GetSDLValue()));
	props->Set(Property(prefix + ".thinwalled")(thinWalled));
	props->Set(Material::ToProperties(imgMapCache, useRealFileName));

	return props;
}
// vim: autoindent noexpandtab tabstop=4 shiftwidth=4
