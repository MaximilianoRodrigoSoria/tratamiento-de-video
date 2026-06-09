@echo off
docker compose run --rm --build restaurador python app/pipeline.py --mode analyze-only
pause
