"""Provide versioned synthetic receipt images and hand-labelled ground truth."""

from dataclasses import dataclass
from io import BytesIO

from PIL import Image, ImageDraw, ImageFilter, ImageFont


@dataclass(frozen=True)
class ReferenceLine:
    """Describe a printed purchase line and the expected structured fields."""

    printed_name: str
    name: str | None
    subcategory_id: int | None
    total: float
    quantity: int | None = 1
    weight_kg: float | None = None
    aliases: tuple[str, ...] = ()

    def fields(self) -> dict:
        """Return the expected receipt fields for a purchase line."""
        return {
            "normalized_name": self.name,
            "quantity": self.quantity,
            "weight_kg": self.weight_kg,
            "line_total": self.total,
            "subcategory_id": self.subcategory_id,
        }


@dataclass(frozen=True)
class BenchmarkCase:
    """Keep the image generation inputs together with the expected ticket."""

    id: str
    store: str | None
    date: str | None
    lines: tuple[ReferenceLine, ...]
    discount: float = 0
    angle: float = 0
    ink: str = "#282623"
    blur: float = 0

    def image(self) -> bytes:
        """Render a deterministic Spanish receipt or a non-receipt control as PNG."""
        printed_lines = len(self.lines) + int(bool(self.discount))
        image = Image.new("RGB", (640, max(440, 230 + 38 * printed_lines)), "#faf7ed")
        draw = ImageDraw.Draw(image)
        heading = ImageFont.load_default(size=30)
        text = ImageFont.load_default(size=24)
        ink = self.ink
        if self.store is None or self.date is None:
            draw.text((40, 100), "Horario de apertura", font=heading, fill=ink)
            draw.text((40, 150), "Lunes a viernes: 09:00 - 19:00", font=text, fill=ink)
        else:
            year, month, day = self.date.split("-")
            draw.text((35, 25), self.store, font=heading, fill=ink)
            draw.text((35, 70), f"Fecha: {day}/{month}/{year}", font=text, fill=ink)
            draw.line((35, 110, 605, 110), fill=ink)
            y = 130
            for line in self.lines:
                quantity = (
                    f"{line.weight_kg:.3f} kg".replace(".", ",")
                    if line.weight_kg is not None else f"{line.quantity} ud"
                )
                draw.text((35, y), line.printed_name, fill=ink, font=text)
                draw.text((455, y), quantity, fill=ink, font=text, anchor="ra")
                draw.text((605, y), _euros(line.total), fill=ink, font=text, anchor="ra")
                y += 38
            if self.discount:
                draw.text((35, y), "Cupón descuento", fill=ink, font=text)
                draw.text((605, y), _euros(-self.discount), fill=ink, font=text, anchor="ra")
                y += 38
            draw.line((35, y, 605, y), fill=ink)
            total = sum(line.total for line in self.lines) - self.discount
            draw.text((605, y + 15), f"TOTAL   {_euros(total)}", font=heading, fill=ink, anchor="ra")
            draw.text((35, y + 64), "Pagado con tarjeta", font=text, fill=ink)
        if self.angle:
            image = image.rotate(self.angle, resample=Image.Resampling.BICUBIC, expand=True, fillcolor="#c5bfaf")
        if self.blur:
            image = image.filter(ImageFilter.GaussianBlur(self.blur))
        with BytesIO() as buffer:
            image.save(buffer, "PNG")
            return buffer.getvalue()


def _euros(amount: float) -> str:
    """Format the printed euro amount using a decimal comma."""
    return f"{amount:.2f} €".replace(".", ",")


CASES = (
    BenchmarkCase("groceries", "Mercado del Parque", "2026-11-18", (
        ReferenceLine("LECHE SEMI", "Leche semidesnatada", 72, 1.90, quantity=2),
        ReferenceLine("MANZANA GOLDEN", "Manzana Golden", 27, 1.20, quantity=None, weight_kg=0.8),
        ReferenceLine("ARROZ INTEGRAL", "Arroz integral", 118, 1.65),
    )),
    BenchmarkCase("discount-and-repeat", "Alimentación Sierra", "2026-11-20", (
        ReferenceLine("PAN DE MOLDE", "Pan de molde", 60, 1.40),
        ReferenceLine("CHAMPÚ", "Champú", 199, 2.80),
        ReferenceLine("PAN DE MOLDE", "Pan de molde", 60, 2.80, quantity=2),
        ReferenceLine("AGUA MINERAL", "Agua mineral", 156, 0.75),
    ), discount=0.45),
    BenchmarkCase("out-of-catalog", "Bazar Los Olivos", "2026-12-01", (
        ReferenceLine("CUADERNO A5", "Cuaderno A5", None, 2.60),
        ReferenceLine("DETERGENTE ROPA", "Detergente para ropa", 226, 4.65, aliases=("Detergente ropa",)),
        ReferenceLine("TOALLITAS BEBÉ", "Toallitas para bebé", 217, 1.90, aliases=("Toallitas bebé",)),
    )),
    BenchmarkCase("rotated", "Supermercado Alameda", "2026-12-02", (
        ReferenceLine("CAFÉ MOLIDO", "Café molido", 83, 3.10),
        ReferenceLine("PECHUGA DE POLLO", "Pechuga de pollo", 38, 4.79, quantity=None, weight_kg=0.625),
        ReferenceLine("YOGUR GRIEGO", "Yogur griego", 109, 3.0, quantity=3),
    ), angle=5),
    BenchmarkCase("non-receipt", None, None, ()),
    BenchmarkCase("long-receipt", "Autoservicio La Plaza", "2026-11-25", (
        ReferenceLine("ARROZ BASMATI", "Arroz basmati", 118, 2.45),
        ReferenceLine("CHOCOLATE NEGRO", "Chocolate negro", 92, 3.40, quantity=2),
        ReferenceLine("JABÓN DE MANOS", "Jabón de manos", 187, 1.65),
        ReferenceLine("ACEITUNAS VERDES", "Aceitunas verdes", 135, 2.65),
        ReferenceLine("PAN DE MOLDE", "Pan de molde", 60, 1.40),
        ReferenceLine("ATÚN EN ACEITE", "Atún en aceite", 122, 3.20),
        ReferenceLine("ESPAGUETIS", "Espaguetis", 120, 0.95, aliases=("Espagueti",)),
        ReferenceLine("HUEVOS CAMPEROS", "Huevos camperos", 77, 2.80),
    )),
    BenchmarkCase("faded-print", "Alimentación Azahar", "2026-11-26", (
        ReferenceLine("YOGUR NATURAL", "Yogur natural", 104, 3.12, quantity=2),
        ReferenceLine("NARANJA DE ZUMO", "Naranja de zumo", 27, 2.25, quantity=None,
                      weight_kg=1.25, aliases=("Naranja para zumo", "Naranjas de zumo", "Naranjas para zumo")),
        ReferenceLine("LIMPIACRISTALES", "Limpiacristales", 235, 1.85),
        ReferenceLine("COPOS DE AVENA", "Copos de avena", 78, 1.70),
    ), ink="#a2998b", blur=0.65),
    BenchmarkCase("unreadable-name", "Tienda Paseo del Río", "2026-11-28", (
        ReferenceLine("██████", None, None, 1.50),
        ReferenceLine("PILAS ALCALINAS AA", "Pilas alcalinas AA", 239, 5.80, quantity=2),
        ReferenceLine("AGUA CON GAS", "Agua con gas", 156, 0.65),
    )),
    BenchmarkCase("small-weighted-amounts", "Fruitería Estación", "2026-12-03", (
        ReferenceLine("AJO MORADO", "Ajo morado", 29, 0.50, quantity=None, weight_kg=0.095),
        ReferenceLine("LIMÓN", "Limón", 27, 0.75, quantity=None, weight_kg=0.325, aliases=("Limones",)),
        ReferenceLine("LECHUGA ROMANA", "Lechuga romana", 28, 1.25),
    ), angle=-3),
)
