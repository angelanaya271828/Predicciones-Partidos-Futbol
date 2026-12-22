"""Genera versiones en blanco y con fondo transparente de los logos, para fondos oscuros.

Uso desde la raíz del proyecto:
    python -m src.logos                                  # La Liga y luego la Premier League
    python -m src.logos --ligas premier --modo silueta --tam 256
"""
from pathlib import Path
import numpy as np
from PIL import Image
from scipy import ndimage

TAM = 256        # lienzo final TAM x TAM
MARGEN = 0.08     # 8% de margen alrededor del escudo


def _estandarizar(img_rgba: Image.Image, tam=TAM, margen=MARGEN) -> Image.Image:
    """Deja la imagen centrada, sin deformarla, en un lienzo cuadrado transparente.

    Recorta al contenido visible (canal alfa), la escala para que quepa dentro del
    lienzo respetando el margen y la centra.

    Args:
        img_rgba: imagen RGBA con transparencia.
        tam: lado del lienzo final, en píxeles.
        margen: fracción del lado que se deja libre en cada borde (0.08 = 8 %).

    Returns:
        Imagen RGBA de tam x tam.
    """
    caja = img_rgba.getchannel("A").point(lambda a: 255 if a > 8 else 0).getbbox()
    if caja:
        img_rgba = img_rgba.crop(caja)

    objetivo = int(tam * (1 - 2 * margen))
    img_rgba.thumbnail((objetivo, objetivo), Image.LANCZOS)  # conserva proporción

    lienzo = Image.new("RGBA", (tam, tam), (0, 0, 0, 0))
    x = (tam - img_rgba.width) // 2
    y = (tam - img_rgba.height) // 2
    lienzo.paste(img_rgba, (x, y), img_rgba)
    return lienzo


def logo_a_blanco(ruta_entrada, ruta_salida, modo="detalle",
                  umbral_fondo=240, tam=TAM) -> None:
    """Convierte un logo a blanco con fondo transparente y lo estandariza.

    El fondo se detecta como la región casi blanca conectada a los bordes, así que
    los blancos internos del escudo se conservan. El logo se pinta de blanco y el
    canal alfa define su forma según el modo:

    - "detalle": lo oscuro queda opaco y lo claro transparente (conserva los detalles).
    - "silueta": todo el escudo queda en blanco sólido, sin detalles.

    Cualquier otro valor de ``modo`` se trata como "detalle". Si el original es más
    pequeño que ``tam``, se amplía antes de procesarlo. Si el archivo de salida ya
    existe, se sobrescribe.

    Args:
        ruta_entrada: ruta del logo original.
        ruta_salida: ruta del PNG resultante; las carpetas faltantes se crean.
        modo: "detalle" o "silueta".
        umbral_fondo: valor mínimo (0-255) de los tres canales RGB para considerar
            un píxel como fondo.
        tam: lado del lienzo cuadrado final, en píxeles.
    """
    img = Image.open(ruta_entrada).convert("RGBA")

    # Subir resolución antes de procesar si el original es pequeño (mejor calidad)
    if max(img.size) < tam:
        k = tam / max(img.size)
        img = img.resize((round(img.width * k), round(img.height * k)), Image.LANCZOS)

    rgba = np.array(img).astype(np.float32)
    rgb, alfa_orig = rgba[..., :3], rgba[..., 3] / 255.0

    # Fondo = casi blanco/transparente conectado a los bordes
    candidato = (rgb.min(axis=2) >= umbral_fondo) | (alfa_orig < 0.05)
    etiquetas, _ = ndimage.label(candidato)
    bordes = np.unique(np.concatenate([
        etiquetas[0, :], etiquetas[-1, :], etiquetas[:, 0], etiquetas[:, -1]
    ]))
    fondo = np.isin(etiquetas, bordes[bordes != 0])

    escudo = ndimage.binary_fill_holes(~fondo)
    mascara = ndimage.gaussian_filter(escudo.astype(np.float32), sigma=1.5)

    if modo == "silueta":
        alfa = mascara
    else:
        lum = rgb @ np.array([0.299, 0.587, 0.114]) / 255.0
        alfa = np.clip((1.0 - lum) * 1.3, 0, 1) * mascara
        alfa = np.maximum(alfa, mascara * 0.15)

    salida = np.zeros((*alfa.shape, 4), dtype=np.uint8)
    salida[..., :3] = 255
    salida[..., 3] = (alfa * 255).astype(np.uint8)

    final = _estandarizar(Image.fromarray(salida, "RGBA"), tam=tam)
    Path(ruta_salida).parent.mkdir(parents=True, exist_ok=True)
    final.save(ruta_salida, optimize=True)


def procesar_carpeta(entrada, salida, modo="detalle", tam=TAM) -> None:
    """Procesa con ``logo_a_blanco`` todos los PNG de una carpeta, conservando el nombre.

    Args:
        entrada: carpeta con los logos originales.
        salida: carpeta de destino; se crea si no existe y sus archivos se sobrescriben.
        modo: "detalle" o "silueta".
        tam: lado del lienzo cuadrado final, en píxeles.
    """
    for f in sorted(Path(entrada).glob("*.png")):
        logo_a_blanco(f, Path(salida) / f.name, modo=modo, tam=tam)
        print(f"OK  {f.name}")


def procesar_catalogo(origen: dict, destino: dict, modo="detalle", tam=TAM,
                      ligas=None) -> list[str]:
    """Procesa los logos de un catálogo de config_logos.py hacia otro, equipo por equipo.

    Lee cada logo de la ruta que tiene en ``origen`` y lo guarda en la ruta que tiene
    en ``destino`` (misma liga y mismo nombre de equipo). Los logos de origen que no
    existen se omiten y se reportan al final; los equipos sin ruta de destino se
    avisan y se omiten; los archivos de destino existentes se sobrescriben.

    Args:
        origen: catálogo con las rutas de los logos originales (ej. ``LOGOS_A_COLOR``).
        destino: catálogo con las rutas de salida (ej. ``LOGOS_B_AND_W``).
        modo: "detalle" o "silueta".
        tam: lado del lienzo cuadrado final, en píxeles.
        ligas: claves de liga a procesar, en ese orden; por defecto todas.

    Returns:
        Lista de textos "liga / equipo" cuyo logo de origen no existe.
    """
    faltantes = []
    for liga, datos in origen.items():
        if ligas and liga not in ligas:
            continue
        equipos_destino = destino.get(liga, {}).get("equipos", {})
        for equipo, ruta_in in datos["equipos"].items():
            ruta_out = equipos_destino.get(equipo)
            if ruta_out is None:
                print(f"SIN DESTINO  {liga} / {equipo}")
                continue
            if not Path(ruta_in).exists():
                faltantes.append(f"{liga} / {equipo}")
                continue
            logo_a_blanco(ruta_in, ruta_out, modo=modo, tam=tam)
            print(f"OK  {liga} / {equipo}")
    if faltantes:
        print(f"\nFaltan {len(faltantes)} logos de origen:")
        for f in faltantes:
            print(f"  - {f}")
    return faltantes


if __name__ == "__main__":
    import argparse

    from src.config_logos import LOGOS_A_COLOR, LOGOS_B_AND_W

    ALIAS = {"laliga": "ESP-La Liga", "premier": "ENG-Premier League"}

    parser = argparse.ArgumentParser(
        description="Genera los logos de b-and-w a partir de los de color. "
                    "Procesa las ligas en el orden indicado y sobrescribe los archivos existentes."
    )
    parser.add_argument("--ligas", nargs="+", default=["laliga", "premier"],
                        help="alias (laliga, premier) o claves del catálogo; se procesan en este orden")
    parser.add_argument("--modo", choices=["detalle", "silueta"], default="detalle")
    parser.add_argument("--tam", type=int, default=TAM, help=f"lado del lienzo cuadrado (por defecto {TAM})")
    args = parser.parse_args()

    ligas = [ALIAS.get(n.lower(), n) for n in args.ligas]
    desconocidas = [n for n, l in zip(args.ligas, ligas) if l not in LOGOS_A_COLOR]
    if desconocidas:
        parser.error(f"ligas desconocidas: {desconocidas}. Disponibles: {list(LOGOS_A_COLOR)}")

    resumen = {}
    for liga in ligas:
        print(f"\n=== {liga} ===")
        resumen[liga] = procesar_catalogo(
            LOGOS_A_COLOR, LOGOS_B_AND_W, modo=args.modo, tam=args.tam, ligas=[liga]
        )

    print("\nResumen")
    for liga, faltan in resumen.items():
        print(f"  {liga}: {len(faltan)} logos de origen faltantes")