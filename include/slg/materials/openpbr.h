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

#ifndef _SLG_OPENPBRMAT_H
#define	_SLG_OPENPBRMAT_H

#include "slg/materials/material.h"

namespace slg {

//------------------------------------------------------------------------------
// OpenPBR Surface material (CPU only for now)
//
// A compact implementation of the ASWF OpenPBR Surface layer stack as a lobe
// mixture with albedo scaling ("Reduction to a mixture of lobes" in the spec):
//
//   fuzz (Charlie sheen)
//   coat (GGX dielectric, tint, darkening)
//   base = mix(dielectric base, metal (F82 tint), metalness)
//   dielectric base = specular (GGX dielectric) over diffuse (Oren-Nayar)
//   thin-walled subsurface = diffuse translucency (leaves, paper, curtains)
//
// Not (yet) supported: specular transmission, volumetric subsurface
// (approximated by a diffuse lobe), thin film, rotation of the anisotropy.
//
// SDL property names follow the SuperLuxCore fork (scene.materials.X.type =
// openpbr, basecolor, basemetalness, specularroughness, coatweight, ...).
//
// References:
//   - OpenPBR Surface v1.1 specification (AcademySoftwareFoundation/OpenPBR)
//   - F82 tint: Kutz et al. 2021, "Novel aspects of the Adobe Standard Material"
//   - VNDF sampling: Heitz 2018, "Sampling the GGX Distribution of Visible Normals"
//   - Sheen: Estevez, Kulla 2017, "Production Friendly Microfacet Sheen BRDF"
//------------------------------------------------------------------------------

class OpenPBRMaterial : public Material {
public:
	OpenPBRMaterial(TextureConstPtr frontTransp, TextureConstPtr backTransp,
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
		const bool thinWalled);

	virtual MaterialType GetType() const { return OPENPBR; }
	virtual BSDFEvent GetEventTypes() const {
		return DIFFUSE | GLOSSY | REFLECT | (thinWalled ? TRANSMIT : NONE);
	};

	virtual luxrays::Spectrum Albedo(const HitPoint &hitPoint) const;

	virtual luxrays::Spectrum Evaluate(const HitPoint &hitPoint,
		const luxrays::Vector &localLightDir, const luxrays::Vector &localEyeDir,
		BSDFEvent *event, float *directPdfW = NULL, float *reversePdfW = NULL) const;
	virtual luxrays::Spectrum Sample(const HitPoint &hitPoint,
		const luxrays::Vector &localFixedDir, luxrays::Vector *localSampledDir,
		const float u0, const float u1, const float passThroughEvent,
		float *pdfW, BSDFEvent *event) const;
	virtual void Pdf(const HitPoint &hitPoint,
		const luxrays::Vector &localLightDir, const luxrays::Vector &localEyeDir,
		float *directPdfW, float *reversePdfW) const;

	virtual void AddReferencedTextures(std::unordered_set<const Texture *> &referencedTexs) const;
	virtual void UpdateTextureReferences(TextureConstRef oldTex, TextureRef newTex);

	virtual luxrays::PropertiesUPtr ToProperties(const ImageMapCache &imgMapCache,
		const bool useRealFileName) const;

	// Used by the GPU material compiler
	TextureConstPtr GetBaseWeight() const { return BaseWeight; }
	TextureConstPtr GetBaseColor() const { return BaseColor; }
	TextureConstPtr GetBaseMetalness() const { return BaseMetalness; }
	TextureConstPtr GetBaseDiffuseRoughness() const { return BaseDiffuseRoughness; }
	TextureConstPtr GetSpecularWeight() const { return SpecularWeight; }
	TextureConstPtr GetSpecularColor() const { return SpecularColor; }
	TextureConstPtr GetSpecularRoughness() const { return SpecularRoughness; }
	TextureConstPtr GetSpecularAnisotropy() const { return SpecularAnisotropy; }
	TextureConstPtr GetSpecularIor() const { return SpecularIor; }
	TextureConstPtr GetSubsurfaceWeight() const { return SubsurfaceWeight; }
	TextureConstPtr GetSubsurfaceColor() const { return SubsurfaceColor; }
	TextureConstPtr GetCoatWeight() const { return CoatWeight; }
	TextureConstPtr GetCoatColor() const { return CoatColor; }
	TextureConstPtr GetCoatRoughness() const { return CoatRoughness; }
	TextureConstPtr GetCoatIor() const { return CoatIor; }
	TextureConstPtr GetCoatDarkening() const { return CoatDarkening; }
	TextureConstPtr GetFuzzWeight() const { return FuzzWeight; }
	TextureConstPtr GetFuzzColor() const { return FuzzColor; }
	TextureConstPtr GetFuzzRoughness() const { return FuzzRoughness; }
	bool IsThinWalled() const { return thinWalled; }

	// Per hit point evaluated parameters (public for the helper functions)
	struct Params {
		luxrays::Spectrum baseColor, specColor, sssColor, coatColor, fuzzColor;
		float baseWeight, metalness, diffuseRoughness;
		float specWeight, specAlphaX, specAlphaY, specIor;
		float sssWeight;
		float coatWeight, coatAlpha, coatIor, coatDarkening;
		float fuzzWeight, fuzzRoughness;
		bool thinWalled;
	};

private:
	void EvaluateParams(const HitPoint &hitPoint, Params &p) const;

	TextureConstPtr BaseWeight, BaseColor, BaseMetalness, BaseDiffuseRoughness;
	TextureConstPtr SpecularWeight, SpecularColor, SpecularRoughness,
			SpecularAnisotropy, SpecularIor;
	TextureConstPtr SubsurfaceWeight, SubsurfaceColor;
	TextureConstPtr CoatWeight, CoatColor, CoatRoughness, CoatIor, CoatDarkening;
	TextureConstPtr FuzzWeight, FuzzColor, FuzzRoughness;
	bool thinWalled;
};

}

#endif	/* _SLG_OPENPBRMAT_H */
