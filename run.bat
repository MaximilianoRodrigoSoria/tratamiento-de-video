@echo off
setlocal enabledelayedexpansion
set "THREADS="
set "ECOLABEL=OFF (rapido, mas calor)"
:menu
cls
echo ==================================================
echo    VIDEO RESTAURADOR - Menu
echo ==================================================
echo    Copia tus videos en la carpeta  input\
echo    Modo eco: %ECOLABEL%   (tecla E para cambiar)
echo --------------------------------------------------
echo   RESTAURAR IMAGEN (todo junto)
echo    1) Restaurar - Rapido      (color + nitidez auto)
echo    2) Restaurar - Calidad     (color + escala 1080)
echo    3) Restaurar con IA        (Real-ESRGAN x4, GPU)
echo    4) Analizar (solo diagnostico, no modifica)
echo --------------------------------------------------
echo   OPERACIONES SUELTAS (imagen)
echo    5) Solo corregir color
echo    6) Solo quitar ruido
echo    7) Solo nitidez
echo    8) Solo escalar a 1080 (Lanczos)
echo --------------------------------------------------
echo   AUDIO / TEXTO
echo    9) Solo subtitular en espanol
echo   10) Solo traducir audio - DOBLAJE (experimental)
echo   11) Restaurar + subtitular en espanol
echo   12) Re-subtitular (aplicar SRT editado de output\)
echo --------------------------------------------------
echo   OTROS
echo   13) Verificar Real-ESRGAN en la imagen
echo   14) Menu interactivo clasico
echo    E) Modo eco ON/OFF       0) Salir
echo ==================================================
set /p op="Elegi una opcion: "

if "%op%"=="1" goto rapido
if "%op%"=="2" goto calidad
if "%op%"=="3" goto ia
if "%op%"=="4" goto analizar
if "%op%"=="5" goto solocolor
if "%op%"=="6" goto soloruido
if "%op%"=="7" goto solonitidez
if "%op%"=="8" goto soloescala
if "%op%"=="9" goto solosub
if "%op%"=="10" goto doblar
if "%op%"=="11" goto subtitular
if "%op%"=="12" goto resub
if "%op%"=="13" goto verificar
if "%op%"=="14" goto clasico
if /i "%op%"=="e" goto eco
if "%op%"=="0" exit /b
echo.
echo Opcion invalida.
pause
goto menu

:eco
if defined THREADS goto eco_off
set "THREADS=--threads 2"
set "ECOLABEL=ON (mas lento, menos calor)"
goto menu
:eco_off
set "THREADS="
set "ECOLABEL=OFF (rapido, mas calor)"
goto menu

:rapido
docker compose run --rm --build restaurador python app/pipeline.py --mode auto --color skin-lut --sharpen auto --label restaurado %THREADS%
goto fin

:calidad
docker compose run --rm --build restaurador python app/pipeline.py --mode auto --color skin-lut --scale 1080 --sharpen medium --label calidad %THREADS%
goto fin

:ia
set /p nf="Cuantos frames procesar con IA [Enter=300, 0=todos]: "
if "%nf%"=="" set nf=300
echo Corriendo super-resolucion IA (usa la GPU). Puede tardar y calentar la placa.
docker compose run --rm --build --gpus all restaurador python app/pipeline.py --mode auto --color skin-lut --upscale ai --upscale-factor 4 --max-frames %nf% --label ia %THREADS%
goto fin

:analizar
docker compose run --rm --build restaurador python app/pipeline.py --mode analyze-only %THREADS%
goto fin

:solocolor
echo Solo corrige color (sin ruido, nitidez ni escala).
docker compose run --rm --build restaurador python app/pipeline.py --mode auto --color skin-lut --denoise off --contrast off --sharpen off --label color %THREADS%
goto fin

:soloruido
echo Solo reduce ruido (sin tocar color ni nitidez).
docker compose run --rm --build restaurador python app/pipeline.py --mode auto --color none --denoise medium --contrast off --sharpen off --label ruido %THREADS%
goto fin

:solonitidez
echo Solo aplica nitidez (sin color, ruido ni escala).
docker compose run --rm --build restaurador python app/pipeline.py --mode auto --color none --denoise off --contrast off --sharpen strong --label nitidez %THREADS%
goto fin

:soloescala
echo Solo reescala a 1080 con Lanczos (sin otras correcciones).
docker compose run --rm --build restaurador python app/pipeline.py --mode auto --color none --denoise off --contrast off --sharpen off --scale 1080 --label escala1080 %THREADS%
goto fin

:solosub
echo Subtitula en espanol SIN tocar la imagen. Genera *_subtitulado.mp4 y .srt
set /p al="Idioma del audio [Enter=auto, en=ingles, es=espanol]: "
if "%al%"=="" set al=auto
docker compose run --rm --build restaurador python app/pipeline.py --mode subtitle-only --subtitles hard --subtitle-lang es --audio-lang %al% %THREADS%
goto fin

:doblar
echo DOBLAJE EXPERIMENTAL: voz sintetica local en espanol (Piper, sin 403).
set /p al="Idioma del audio [Enter=auto, en=ingles, es=espanol]: "
if "%al%"=="" set al=auto
docker compose run --rm --build restaurador python app/pipeline.py --mode dub --subtitle-lang es --audio-lang %al% %THREADS%
goto fin

:subtitular
echo Restaura la imagen y agrega subtitulos en espanol (quemados).
set /p al="Idioma del audio [Enter=auto, en=ingles, es=espanol]: "
if "%al%"=="" set al=auto
docker compose run --rm --build restaurador python app/pipeline.py --mode auto --color skin-lut --sharpen auto --subtitles hard --subtitle-lang es --audio-lang %al% --label restaurado_sub %THREADS%
goto fin

:resub
echo Re-aplica los .srt EDITADOS de output\ a sus videos (no transcribe de nuevo).
docker compose run --rm --build restaurador python app/pipeline.py --mode resubtitle --subtitles hard
goto fin

:verificar
echo == Binario Real-ESRGAN en la imagen (si no aparece, no se instalo) ==
docker compose run --rm restaurador ls -la /opt/realesrgan
goto fin

:clasico
docker compose run --rm --build restaurador
goto fin

:fin
echo.
echo --------------------------------------------------
echo  Listo. Revisa la carpeta  output\  y  samples\
echo --------------------------------------------------
pause
goto menu
