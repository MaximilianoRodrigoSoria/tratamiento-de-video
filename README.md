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
