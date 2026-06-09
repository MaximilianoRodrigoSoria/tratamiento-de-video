
import json
import subprocess
from pathlib import Path

from pipeline import configure_logging, run


INPUT = Path("/data/input")
OUTPUT = Path("/data/output")
REPORTS = Path("/data/reports")
SAMPLES = Path("/data/samples")
TEMP = Path("/data/temp")


def pause():
    input("\nPresioná ENTER para continuar...")


def list_videos():
    exts = {".mp4", ".mov", ".avi", ".mkv", ".mpeg", ".mpg", ".wmv", ".m4v"}
    return sorted(p for p in INPUT.iterdir() if p.is_file() and p.suffix.lower() in exts)


def show_videos():
    videos = list_videos()
    if not videos:
        print("\nNo hay videos en input/.")
        print("Copiá uno o dos videos en la carpeta input y volvé a ejecutar.")
        return False

    print("\nVideos detectados:")
    for idx, video in enumerate(videos, 1):
        size_mb = video.stat().st_size / (1024 * 1024)
        print(f"{idx}) {video.name} - {size_mb:.1f} MB")
    return True


def show_reports():
    reports = sorted(REPORTS.glob("*_analysis.json"))
    if not reports:
        print("\nNo hay reportes todavía.")
        return

    print("\nResumen de reportes:")
    for report in reports:
        try:
            data = json.loads(report.read_text(encoding="utf-8"))
            print("-" * 70)
            print(f"Video: {data.get('video')}")
            print(f"Perfil detectado: {data.get('detected_profile')}")
            print(f"R/G/B promedio: {data.get('avg_r'):.1f} / {data.get('avg_g'):.1f} / {data.get('avg_b'):.1f}")
            print(f"Ruido luma: {data.get('noise_score'):.2f}")
            print(f"Ruido croma: {data.get('chroma_noise_score', 0):.2f}")
            print(f"Nitidez: {data.get('sharpness_score'):.2f}")
            print(f"Sobreexposición: {data.get('overexposure_score'):.4f}")
            print(f"Acciones: {data.get('recommended_actions')}")
        except Exception as exc:
            print(f"No se pudo leer {report.name}: {exc}")


def open_folder(path: Path):
    try:
        subprocess.run(["python", "-c", f"import os; os.startfile(r'{path}')"])
    except Exception:
        print(f"Carpeta: {path}")


def main():
    configure_logging()
    for d in [INPUT, OUTPUT, REPORTS, SAMPLES, TEMP]:
        d.mkdir(parents=True, exist_ok=True)

    while True:
        print("\n" + "=" * 72)
        print(" VIDEO RESTAURADOR LOCAL")
        print("=" * 72)
        print("1) Ver videos detectados")
        print("2) Analizar videos")
        print("3) Restaurar videos en modo calidad")
        print("4) Analizar + restaurar automáticamente")
        print("5) Ver resumen de reportes")
        print("6) Salir")
        print("=" * 72)

        option = input("Seleccione una opción: ").strip()

        if option == "1":
            show_videos()
            pause()

        elif option == "2":
            if show_videos():
                run("analyze-only", INPUT, OUTPUT, REPORTS, SAMPLES, TEMP)
            pause()

        elif option == "3":
            if show_videos():
                run("quality", INPUT, OUTPUT, REPORTS, SAMPLES, TEMP)
            pause()

        elif option == "4":
            if show_videos():
                run("auto", INPUT, OUTPUT, REPORTS, SAMPLES, TEMP)
            pause()

        elif option == "5":
            show_reports()
            pause()

        elif option == "6":
            print("Saliendo.")
            break

        else:
            print("Opción inválida.")
            pause()


if __name__ == "__main__":
    main()
