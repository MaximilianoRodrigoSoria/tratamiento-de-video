<!-- dynamic-badges -->
<p align="center">
  <a href="https://github.com/MaximilianoRodrigoSoria/tratamiento-de-video/actions"><img src="https://img.shields.io/github/actions/workflow/status/MaximilianoRodrigoSoria/tratamiento-de-video/ci.yml?style=flat-square&logo=githubactions&logoColor=white&label=CI&labelColor=1A1C1F&color=06C69C" alt="CI"></a>
  <a href="LICENSE"><img src="https://img.shields.io/github/license/MaximilianoRodrigoSoria/tratamiento-de-video?style=flat-square&labelColor=1A1C1F&color=06C69C" alt="License"></a>
  <img src="https://img.shields.io/github/last-commit/MaximilianoRodrigoSoria/tratamiento-de-video?style=flat-square&labelColor=1A1C1F&color=06C69C" alt="Last commit">
  <a href="https://maximilianorodrigosoria.github.io/tratamiento-de-video/"><img src="https://img.shields.io/badge/GitHub_Pages-online-02ECB6?style=flat-square&logo=githubpages&logoColor=white&labelColor=1A1C1F" alt="Pages"></a>
  <img src="https://img.shields.io/badge/Python-3.12-06C69C?style=flat-square&logo=python&logoColor=white&labelColor=1A1C1F" alt="lang">
</p>

# Video Restaurador Local v3

Versión con launcher interactivo.

## Uso recomendado en Windows

1. Descomprimir el ZIP.
2. Copiar uno o dos videos dentro de `input/`.
3. Ejecutar:

```cmd
run.bat
```

O desde terminal:

```cmd
docker compose run --rm restaurador
```

## Opciones del menú

1. Analizar videos
2. Restaurar videos en modo calidad
3. Analizar + restaurar
4. Ver resumen de reportes
5. Salir

## Salidas

- `reports/`: diagnóstico JSON
- `samples/`: fotogramas antes/después
- `output/`: videos corregidos

## Scripts rápidos

Solo analizar:

```cmd
analizar.bat
```

Restaurar directamente:

```cmd
restaurar.bat
```

## Nota

Esta versión conserva audio usando FFmpeg, aplica corrección conservadora de color y genera muestras comparativas.
