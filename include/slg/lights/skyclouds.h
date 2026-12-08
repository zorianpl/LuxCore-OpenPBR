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

#ifndef _SLG_SKYCLOUDS_H
#define	_SLG_SKYCLOUDS_H

#include <string>

#include "luxrays/luxrays.h"
#include "luxrays/core/color/color.h"
#include "luxrays/core/geometry/vector.h"
#include "luxrays/utils/properties.h"
#include "slg/lights/data/fastnoiselite/FastNoiseLite.h"

namespace slg {

//------------------------------------------------------------------------------
// Procedural cloud layer for the Prague Sky Model lights (sky3, sun3)
//
// The clouds live in a spherical shell above the observer (curved earth).
// They are ray marched once, while the sky3 radiance map is baked, and are
// part of that map (background, reflections and lighting). The sun3 light
// uses the transmittance of the clouds along the sun direction.
//
// Shape: a 2D "weather" map (domain warped fBm) decides where clouds are; a 3D
// Perlin-Worley noise with a height profile gives the cumulus shape and a
// Worley noise erodes the edges (as in "The Real-time Volumetric Cloudscapes
// of Horizon Zero Dawn", Schneider 2015). Lighting: Beer-Lambert with the
// multiple scattering approximation of "Physically Based Sky, Atmosphere and
// Cloud Rendering in Frostbite" (Hillaire 2016), dual-lobe Henyey-Greenstein
// phase function, sky ambient light.
//
// Noise: FastNoiseLite (MIT license, see data/fastnoiselite/LICENSE).
//------------------------------------------------------------------------------

struct SkyCloudsParams {
	bool enable = false;
	float coverage = .4f;		// [0, 1] how much of the sky is covered
	float density = 1.f;		// optical thickness multiplier
	float height = 1500.f;		// cloud base above the observer, in m
	float thickness = 1800.f;	// cloud layer thickness, in m
	float scale = 1.f;			// size of the clouds (1 = typical cumulus)
	float detail = .5f;			// [0, 1] erosion of the cloud edges
	int seed = 0;
	float offsetX = 0.f, offsetY = 0.f;	// position of the cloud field, in m
	bool sunShadow = true;		// clouds dim the sun3 light

	// Look tuning (hidden properties clouds.tune.*): sizes in m at scale 1
	struct Tune {
		float weatherSize = 7000.f, weatherLo = .35f, weatherHi = .65f;
		float perlinSize = 2600.f, worleySize = 700.f, worleyMix = .6f;
		float detailSize = 220.f, erosion = .45f;
		float sigma = .02f, ambient = .8f;
		float msA = .7f, msB = .4f, msC = .4f;
		int msOctaves = 5;
		float profileBase = .12f, profileTop = .45f;
		float minTop = .3f, detailFadeDistance = 12000.f;
		float worleyCarve = .65f, sharpness = 2.5f;
	} tune;

	static SkyCloudsParams FromProperties(const luxrays::Properties &props,
			const std::string &prefix);
	void ToProperties(luxrays::Properties &props, const std::string &prefix) const;
};

class SkyClouds {
public:
	SkyClouds(const SkyCloudsParams &params, const float observerAltitude);

	// All directions are in the light local frame (Z up, unit length).
	// Returns the sky radiance behind the clouds composited with the clouds:
	// skyRadiance * transmittance + in-scattered light, faded by the haze
	// (hazeDistance in m, usually derived from the atmosphere visibility).
	luxrays::Spectrum Composite(const luxrays::Vector &dir,
			const luxrays::Spectrum &skyRadiance,
			const luxrays::Vector &sunDir, const luxrays::Spectrum &sunIrradiance,
			const luxrays::Spectrum &ambientTop, const luxrays::Spectrum &ambientBottom,
			const float hazeDistance, const u_int pixelHash) const;

	// Transmittance of the cloud layer along the given direction
	float Transmittance(const luxrays::Vector &dir) const;

private:
	bool ShellInterval(const luxrays::Vector &dir, double &tMin, double &tMax) const;
	float Density(const float x, const float y, const float h, const bool cheap,
			const float detailWeight = 1.f) const;
	float SunOpticalDepth(const float x, const float y, const float h,
			const luxrays::Vector &sunDir) const;

	SkyCloudsParams params;
	double observerRadius, baseRadius, topRadius;

	FastNoiseLite weatherNoise, weatherWarp, perlinNoise, worleyNoise, detailNoise;
};

}

#endif	/* _SLG_SKYCLOUDS_H */
