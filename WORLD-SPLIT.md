# World split – rozbicie świata na tło / światło / odbicia (2026-12-08)

Gałąź `world-split` (od tagu `wheels-v2.11.2` = oficjalny pyluxcore 2.11.2), tylko lokalnie.
Worktree: `F:\LuxBuild\src` (repo: `F:\Projekty VS\LuxCore`).

## Co robi
Nowe właściwości dla świateł środowiska (infinite, sky2, sun, constantinfinite, distant…), domyślnie wszystko `true`. Stare sceny działają bez zmian.

```
scene.lights.<nazwa>.visibility.camera.enable   = 1   # widoczne bezpośrednio dla kamery (tło)
scene.lights.<nazwa>.visibility.diffuse.enable  = 1   # oświetla przez odbicia rozproszone
scene.lights.<nazwa>.visibility.glossy.enable   = 1   # odbicia błyszczące (rozmyte)
scene.lights.<nazwa>.visibility.specular.enable = 1   # odbicia/przejścia lustrzane (lustro, szkło)
```

W odróżnieniu od starych `visibility.indirect.*` (one blokują tylko trafienie promieniem, a próbkowanie światła i tak je dodaje) nowe role działają na **obie** drogi światła. Dlatego kilka świateł z rozłącznymi rolami sumuje się dokładnie do jednego, jak „Ray Visibility” / Light Path w Cycles.

Przykład (tło i odbicia oryginalne, światło z odbarwionej kopii HDR):
```
tlo:     camera=1 diffuse=0 glossy=0 specular=0  file=hdr.exr
swiatlo: camera=0 diffuse=1 glossy=1 specular=0  file=hdr_sat30.exr
odbicia: camera=0 diffuse=0 glossy=0 specular=1  file=hdr.exr
```
Światło bez roli diffuse i glossy nie bierze udziału w próbkowaniu świateł, więc nie zabiera próbek.

## Zmienione pliki (7)
`include/slg/lights/light.h`, `include/slg/lights/light_types.cl`, `src/slg/lights/light.cpp`, `src/slg/scene/parselights.cpp`, `src/slg/engines/pathtracer.cpp` (CPU), `src/slg/engines/pathoclbase/compilelights.cpp` + `include/slg/engines/pathoclbase/kernels/pathoclbase_funcs.cl` (GPU).

## Testy (scena `F:\LuxBuild\test\test_world.py`: podłoga, kula matowa, glossy2, lustro, HDR 2K)
- Moja kompilacja bez zmian = oficjalny wheel (jasność 1,0000, różnice tylko z szumu).
- Z łatką, scena „jeden” = oficjalny (stare sceny bez zmian).
- „Trzy światła z rolami” = „jedno światło”: CPU 1,0000 i GPU (CUDA 3090) 1,0000, różnice na poziomie szumu.
- Wizualnie: `F:\LuxBuild\test\porownanie_swiat.png`.
- Ograniczenie: dla materiałów mieszanych (np. glossy2) rola jest wybierana z rodzaju zdarzenia BSDF, nie z osobnych płatów jak w Cycles. W teście różnic nie widać.
- Niebo widziane przez szybę liczy się jako „specular” (jak odbicia), nie jako tło.

## Budowanie (Windows, Python 3.13 = Blender 5.1)
- Narzędzia w `F:\LuxBuild` (Python 3.13 przez uv, conan 2.21, cmake, ninja z pip; MSVC z `D:\BuildTools`). Nic nie instalowane systemowo.
- `F:\LuxBuild\build-wheel.bat` → `wheels\raw`, potem `F:\LuxBuild\repair.bat <wheel> <katalog>` (delvewheel + win-recompose, jak w CI).
- Pełna kompilacja ~25 min, przyrostowa po zmianie kilku plików kilka minut. Pierwsze uruchomienie GPU kompiluje kernele ~3 min (potem cache).
- Brak: wheel Linux (Colab/vast) i Python 3.11.

## Dalej
1. Dodatek BlendLuxCore: w zakładce World trzy sloty (Tło / Światło / Odbicia) + suwak saturacji światła (dodatek liczy kopię HDR).
2. Test w Blenderze 5.1 na prawdziwej scenie (podmiana pyluxcore tylko za zgodą Adama).
3. Wheel Linux.
