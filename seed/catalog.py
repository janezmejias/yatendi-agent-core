"""An invented catalog: a wholesaler of food-service packaging and disposables.

Every product, price and stock level here is made up. The catalog is generated,
not hand-written, for one reason: search needs something hard to work on. A few
dozen distinct products would make any retrieval method look good. A few hundred
that differ only in size, wall, lining or material is what a real catalog looks
like, and it is where exact item numbers, filters and reranking earn their keep.

The generator is deterministic: the same seed gives the same catalog, item
numbers included, so tests and the retrieval eval can rely on it.
"""

from __future__ import annotations

import random
import uuid
from collections.abc import Callable, Iterator
from dataclasses import dataclass
from datetime import date, timedelta
from decimal import Decimal
from itertools import product as combos

from yatendi.domain.catalog import CasePack, PriceBreak, Product, Variant

NAMESPACE = uuid.uuid5(uuid.NAMESPACE_URL, "https://example.com/yatendi-agent-core/seed")

_CODES = {
    "white": "WH", "kraft": "KR", "black": "BK", "clear": "CL", "natural": "NA",
    "red": "RD", "blue": "BL", "silver": "SV",
}  # fmt: skip
VariantSpec = tuple[str, str | None, str | None]  # (SKU suffix, color, size)

# Row shapes of the small tables below: name, description, attributes, then numbers.
_Simple = tuple[str, str, dict[str, object], int, float]
_WithVariants = tuple[str, str, dict[str, object], tuple[VariantSpec, ...], int, float]
_Full = tuple[str, str, dict[str, object], tuple[VariantSpec, ...], int, float, float, float]


@dataclass(frozen=True)
class Spec:
    category: str
    name: str
    description: str
    attributes: dict[str, object]
    variants: tuple[VariantSpec, ...]
    units_per_case: int
    unit_price: float
    unit_lb: float
    unit_cubic_in: float


def colors(*names: str) -> tuple[VariantSpec, ...]:
    return tuple((_CODES[name], name, None) for name in names)


def sizes(*names: str) -> tuple[VariantSpec, ...]:
    return tuple((name, None, name) for name in names)


# --- product families ----------------------------------------------------------


def hot_cups() -> Iterator[Spec]:
    base = {4: 0.035, 8: 0.048, 10: 0.055, 12: 0.062, 16: 0.078, 20: 0.095}
    lid = {4: 62, 8: 80, 10: 90, 12: 90, 16: 90, 20: 90}
    walls = {
        "single": (
            "Single-Wall",
            1.0,
            1000,
            "A light, economical paper cup for coffee, tea and hot chocolate. For very hot pours, pair it with a sleeve.",
        ),
        "double": (
            "Double-Wall",
            1.9,
            500,
            "Two layers of paperboard with an air gap between them keep the drink hot and the outside comfortable to hold, so no sleeve is needed.",
        ),
        "ripple": (
            "Ripple-Wall",
            2.1,
            500,
            "A corrugated outer layer gives grip and insulation for hot drinks to go. No sleeve needed.",
        ),
    }
    linings = {
        "pe": ("", 1.0, False, "Polyethylene lining; recyclable where paper-cup recycling exists."),
        "pla": (
            "Compostable ",
            1.25,
            True,
            "Lined with plant-based PLA instead of plastic; commercially compostable.",
        ),
    }
    for size, (wall, w), (lining, n) in combos(base, walls.items(), linings.items()):
        yield Spec(
            category="hot-cups",
            name=f"{size} oz {n[0]}{w[0]} Paper Hot Cup",
            description=f"{w[3]} {n[3]} Takes {lid[size]} mm lids.",
            attributes={"family": "hot-cup", "size_oz": size, "wall": wall, "lining": lining,
                        "material": "paper", "compostable": n[2], "lid_mm": lid[size]},
            variants=colors("white") if size == 4 else colors("white", "kraft", "black"),
            units_per_case=w[2],
            unit_price=base[size] * w[1] * n[1],
            unit_lb=0.012 + size * 0.0011 * w[1],
            unit_cubic_in=3.2 + size * 0.75 * (1.0 if wall == "single" else 1.5),
        )  # fmt: skip


def cold_cups() -> Iterator[Spec]:
    base = {9: 0.052, 12: 0.058, 16: 0.066, 20: 0.078, 24: 0.089, 32: 0.118}
    lid = {9: 78, 12: 98, 16: 98, 20: 98, 24: 98, 32: 107}
    materials = {
        "pet": (
            "PET",
            1.0,
            False,
            "Crystal-clear, rigid PET that shows off iced coffee, smoothies and juices. Recyclable (#1).",
        ),
        "pp": (
            "Polypropylene",
            0.85,
            False,
            "Translucent, flexible polypropylene that resists cracking; a lower-cost cup for fountain drinks and iced tea. Recyclable (#5).",
        ),
        "pla": (
            "Compostable PLA",
            1.35,
            True,
            "Clear cup made from plant-based PLA; commercially compostable. For cold drinks only: it softens above 105 F.",
        ),
    }
    for size, (material, m) in combos(base, materials.items()):
        yield Spec(
            category="cold-cups",
            name=f"{size} oz {m[0]} Cold Cup",
            description=f"{m[3]} Takes {lid[size]} mm lids.",
            attributes={"family": "cold-cup", "size_oz": size, "material": material,
                        "compostable": m[2], "lid_mm": lid[size]},
            variants=colors("clear"),
            units_per_case=1000 if size <= 16 else 600 if size <= 24 else 300,
            unit_price=base[size] * m[1],
            unit_lb=0.014 + size * 0.0009,
            unit_cubic_in=4.0 + size * 0.9,
        )  # fmt: skip


def lids() -> Iterator[Spec]:
    hot_styles = {
        "sip": (
            "Sip-Through Lid",
            "Flat lid with a raised drinking spout and a vent hole, for coffee and tea on the go.",
        ),
        "dome": (
            "Dome Sip Lid",
            "Raised dome leaves room for foam and whipped cream on lattes and cappuccinos.",
        ),
    }
    hot_materials = {
        "ps": ("", 1.0, False, "Polystyrene."),
        "cpla": ("Compostable ", 1.6, True, "Heat-resistant CPLA; commercially compostable."),
    }
    for mm, (style, s), (material, m) in combos(
        (62, 80, 90), hot_styles.items(), hot_materials.items()
    ):
        yield Spec(
            category="lids",
            name=f"{mm} mm {m[0]}{s[0]} for Hot Cups",
            description=f"{s[1]} {m[3]} Fits {mm} mm paper hot cups.",
            attributes={"family": "hot-lid", "lid_mm": mm, "style": style, "material": material,
                        "compostable": m[2]},
            variants=colors("white", "black"),
            units_per_case=1000,
            unit_price=(0.021 + mm * 0.00025) * m[1] * (1.15 if style == "dome" else 1.0),
            unit_lb=0.007,
            unit_cubic_in=1.6,
        )  # fmt: skip
    cold_styles = {
        "flat": ("Flat Lid with Straw Slot", "Flat lid with a cross-cut slot for a straw."),
        "dome": (
            "Dome Lid",
            "High dome with a wide opening, for whipped cream, toppings and thick shakes.",
        ),
        "sip": ("Strawless Sip Lid", "Sip opening for drinking without a straw."),
    }
    cold_materials = {"pet": ("PET", 1.0, False), "pla": ("Compostable PLA", 1.4, True)}
    for mm, (style, s), (material, c) in combos(
        (78, 98, 107), cold_styles.items(), cold_materials.items()
    ):
        yield Spec(
            category="lids",
            name=f"{mm} mm {c[0]} {s[0]} for Cold Cups",
            description=f"{s[1]} Clear {c[0]}. Fits {mm} mm cold cups.",
            attributes={"family": "cold-lid", "lid_mm": mm, "style": style, "material": material,
                        "compostable": c[2]},
            variants=colors("clear"),
            units_per_case=1000,
            unit_price=(0.019 + mm * 0.0002) * c[1] * (1.2 if style != "flat" else 1.0),
            unit_lb=0.006,
            unit_cubic_in=2.2 if style == "dome" else 1.4,
        )  # fmt: skip


def cup_accessories() -> Iterator[Spec]:
    rows: list[_Full] = [
        (
            "Cup Sleeve for 8 oz Cups",
            "Corrugated paper sleeve that keeps fingers off a hot single-wall cup.",
            {"family": "sleeve", "fits_oz": "8"},
            colors("kraft", "white", "black"),
            1200,
            0.034,
            0.008,
            1.1,
        ),
        (
            "Cup Sleeve for 10-20 oz Cups",
            "Corrugated paper sleeve that keeps fingers off a hot single-wall cup. One size covers 10, 12, 16 and 20 oz.",
            {"family": "sleeve", "fits_oz": "10-20"},
            colors("kraft", "white", "black"),
            1200,
            0.038,
            0.009,
            1.3,
        ),
        (
            "2-Cup Molded Fiber Drink Carrier",
            "Molded pulp tray that holds two drinks steady for a walk back to the office or a delivery ride. Made from recycled paper; compostable.",
            {"family": "cup-carrier", "cups": 2, "compostable": True},
            colors("natural"),
            300,
            0.11,
            0.05,
            28.0,
        ),
        (
            "4-Cup Molded Fiber Drink Carrier",
            "Molded pulp tray that holds four drinks steady in one hand, for delivery orders and coffee runs. Made from recycled paper; compostable.",
            {"family": "cup-carrier", "cups": 4, "compostable": True},
            colors("natural"),
            300,
            0.16,
            0.08,
            46.0,
        ),
        (
            "4-Cup Paperboard Carrier with Handle",
            "Folding kraft carrier with a carry handle; ships flat and pops open. Holds four cups up to 24 oz.",
            {"family": "cup-carrier", "cups": 4, "handle": True},
            colors("kraft"),
            200,
            0.42,
            0.11,
            30.0,
        ),
        (
            "Splash Stick Cup Plug",
            "Small stick that plugs the sip hole of a hot cup lid so the drink does not spill in a car or a delivery bag.",
            {"family": "cup-plug"},
            colors("black"),
            2000,
            0.018,
            0.002,
            0.4,
        ),
    ]
    for name, description, attributes, variants, per_case, price, lb, cubic in rows:
        yield Spec("cup-accessories", name, description, attributes, variants, per_case, price, lb, cubic)  # fmt: skip


def food_containers() -> Iterator[Spec]:
    materials = {
        "bagasse": (
            "Sugarcane Fiber",
            1.25,
            True,
            "Made from bagasse, the fiber left after pressing sugarcane. Sturdy, microwave-safe, grease-resistant and commercially compostable.",
        ),
        "pp": (
            "Polypropylene",
            1.0,
            False,
            "Black polypropylene that stands up to hot, saucy food. Microwave-safe; recyclable (#5).",
        ),
        "kraft": (
            "Kraft Paperboard",
            0.9,
            False,
            "Kraft paperboard with a grease-resistant lining.",
        ),
    }
    shapes = {
        "6x6": ("6 x 6 x 3 in", 0.118, "burgers, sandwiches and sides", 55.0),
        "8x8": ("8 x 8 x 3 in", 0.158, "full entrees and combo meals", 96.0),
        "9x9": ("9 x 9 x 3 in", 0.192, "large entrees, platters and salads", 122.0),
        "9x6": ("9 x 6 x 3 in", 0.149, "subs, hoagies, wraps and hot dogs", 81.0),
    }
    for (shape, s), (material, m), compartments in combos(
        shapes.items(), materials.items(), (1, 3)
    ):
        if compartments == 3 and shape in ("6x6", "9x6"):
            continue
        split = (
            "" if compartments == 1 else " Three compartments keep the main and two sides apart."
        )
        yield Spec(
            category="food-containers",
            name=f"{s[0]} {m[0]} Hinged Clamshell" + (", 3-Compartment" if compartments == 3 else ""),
            description=f"Hinged-lid takeout box for {s[2]}. {m[3]}{split}",
            attributes={"family": "clamshell", "shape": shape, "material": material,
                        "compartments": compartments, "compostable": m[2],
                        "microwave_safe": material != "kraft"},
            variants=colors("natural") if material == "bagasse" else colors("black") if material == "pp" else colors("kraft"),
            units_per_case=200,
            unit_price=s[1] * m[1] * (1.08 if compartments == 3 else 1.0),
            unit_lb=0.05,
            unit_cubic_in=s[3] * 0.22,
        )  # fmt: skip
    for number, ounces in (("#1", 26), ("#8", 46), ("#2", 49), ("#3", 66), ("#4", 96)):
        yield Spec(
            category="food-containers",
            name=f"{number} Folding Takeout Box, {ounces} oz",
            description="Fold-top paperboard box with a grease-resistant lining, for noodles, rice bowls, fried chicken and salads. Ships flat; the tab closure locks without tape.",
            attributes={"family": "folding-box", "box_number": number, "size_oz": ounces, "material": "paperboard"},
            variants=colors("kraft", "white"),
            units_per_case=450 if ounces < 60 else 200,
            unit_price=0.14 + ounces * 0.0021,
            unit_lb=0.03 + ounces * 0.0005,
            unit_cubic_in=4.0 + ounces * 0.12,
        )  # fmt: skip
    for ounces, compartments in combos((24, 28, 32, 38), (1, 2)):
        yield Spec(
            category="food-containers",
            name=f"{ounces} oz Rectangular Meal Prep Container with Lid" + (", 2-Compartment" if compartments == 2 else ""),
            description="Black polypropylene base with a clear snap-on lid. Leak-resistant, stackable, and safe for the microwave, freezer and dishwasher; made for meal prep, delivery and catering."
            + (" A divider keeps two foods separate." if compartments == 2 else ""),
            attributes={"family": "meal-prep", "size_oz": ounces, "compartments": compartments,
                        "material": "pp", "microwave_safe": True, "with_lid": True},
            variants=colors("black"),
            units_per_case=150,
            unit_price=0.21 + ounces * 0.0035 + (0.02 if compartments == 2 else 0),
            unit_lb=0.07,
            unit_cubic_in=14.0 + ounces * 0.3,
        )  # fmt: skip
    for inches in (10, 12, 14, 16, 18):
        yield Spec(
            category="food-containers",
            name=f"{inches} in Corrugated Pizza Box",
            description=f"B-flute corrugated box for a {inches} inch pizza. Vents let steam out so the crust stays crisp. Ships flat in bundles of 50.",
            attributes={"family": "pizza-box", "size_in": inches, "material": "corrugated"},
            variants=colors("kraft", "white"),
            units_per_case=50,
            unit_price=0.19 + inches * 0.031,
            unit_lb=0.18 + inches * 0.02,
            unit_cubic_in=inches * inches * 0.5,
        )  # fmt: skip


def bowls() -> Iterator[Spec]:
    materials = {
        "paper": ("Kraft Paper", 1.0, False, "Kraft paper bowl with a moisture-resistant lining."),
        "bagasse": (
            "Sugarcane Fiber",
            1.2,
            True,
            "Molded sugarcane fiber; microwave-safe and commercially compostable.",
        ),
        "pp": (
            "Black Polypropylene",
            1.1,
            False,
            "Rigid black polypropylene; microwave-safe and recyclable (#5).",
        ),
    }
    for ounces, (material, m) in combos((8, 12, 16, 24, 32, 40), materials.items()):
        use = (
            "sides, ice cream and oatmeal"
            if ounces <= 12
            else "poke, grain bowls, salads and burrito bowls"
        )
        yield Spec(
            category="bowls",
            name=f"{ounces} oz {m[0]} Bowl",
            description=f"Round bowl for {use}. {m[3]} Lids are sold separately.",
            attributes={"family": "bowl", "size_oz": ounces, "material": material,
                        "compostable": m[2], "microwave_safe": material != "paper"},
            variants=colors("kraft") if material == "paper" else colors("natural") if material == "bagasse" else colors("black"),
            units_per_case=500 if ounces <= 16 else 300,
            unit_price=(0.058 + ounces * 0.0042) * m[1],
            unit_lb=0.016 + ounces * 0.001,
            unit_cubic_in=3.0 + ounces * 0.5,
        )  # fmt: skip
    for ounces in (8, 12, 16, 32):
        yield Spec(
            category="bowls",
            name=f"{ounces} oz Paper Soup Container with Vented Lid",
            description="Heavy double-poly paper container with a tight vented paper lid, sold as a combo pack. Holds soup, chili, ramen broth and mac and cheese without leaking or going soft.",
            attributes={"family": "soup-container", "size_oz": ounces, "material": "paper", "with_lid": True},
            variants=colors("white", "kraft"),
            units_per_case=250,
            unit_price=0.16 + ounces * 0.0052,
            unit_lb=0.03 + ounces * 0.0012,
            unit_cubic_in=6.0 + ounces * 0.7,
        )  # fmt: skip


def deli_and_portion() -> Iterator[Spec]:
    for ounces in (8, 12, 16, 24, 32):
        yield Spec(
            category="deli-portion",
            name=f"{ounces} oz Clear Deli Container with Lid",
            description="Clear polypropylene tub with a snap-on lid, sold as a combo. One lid size fits every tub. For soups, sauces, cut fruit and prepared salads; safe for the microwave and freezer.",
            attributes={"family": "deli-container", "size_oz": ounces, "material": "pp", "with_lid": True, "microwave_safe": True},
            variants=colors("clear"),
            units_per_case=240,
            unit_price=0.13 + ounces * 0.0038,
            unit_lb=0.035,
            unit_cubic_in=5.0 + ounces * 0.45,
        )  # fmt: skip
    materials = {
        "pp": ("Polypropylene", 1.0, "Translucent polypropylene."),
        "pet": ("PET", 1.3, "Crystal-clear PET."),
        "paper": (
            "Pleated Paper",
            0.7,
            "Pleated white paper; for dry condiments, samples and pills. Not for liquids.",
        ),
    }
    for oz, (material, m) in combos((0.75, 1, 2, 3.25, 4, 5.5), materials.items()):
        yield Spec(
            category="deli-portion",
            name=f"{oz:g} oz {m[0]} Portion Cup",
            description=f"Small cup for sauces, dressings, salsa, dips and tasting samples. {m[2]} Lids are sold separately.",
            attributes={"family": "portion-cup", "size_oz": oz, "material": material},
            variants=colors("white") if material == "paper" else colors("clear", "black") if material == "pp" else colors("clear"),
            units_per_case=2500,
            unit_price=(0.011 + oz * 0.0031) * m[1],
            unit_lb=0.003 + oz * 0.0006,
            unit_cubic_in=0.5 + oz * 0.2,
        )  # fmt: skip
    for fits, material in combos(("0.75-1", "2", "3.25-5.5"), ("pp", "pet")):
        yield Spec(
            category="deli-portion",
            name=f"Clear Lid for {fits} oz {material.upper()} Portion Cups",
            description=f"Snap-on clear lid that keeps sauces and dressings from spilling in a takeout bag. Fits {fits} oz {material.upper()} portion cups.",
            attributes={"family": "portion-lid", "fits_oz": fits, "material": material},
            variants=colors("clear"),
            units_per_case=2500,
            unit_price=0.009 + (0.004 if material == "pet" else 0) + len(fits) * 0.0006,
            unit_lb=0.002,
            unit_cubic_in=0.35,
        )  # fmt: skip


def bags() -> Iterator[Spec]:
    for number, pounds in (("#4", 4), ("#6", 6), ("#8", 8), ("#12", 12), ("#20", 20)):
        yield Spec(
            category="bags",
            name=f"{number} Paper Grocery Bag, {pounds} lb",
            description=f"Flat-bottom paper bag that stands open for packing. Holds up to {pounds} lb; for bakery items, sandwiches and small takeout orders. Recyclable and compostable.",
            attributes={"family": "paper-bag", "capacity_lb": pounds, "handles": False, "compostable": True},
            variants=colors("kraft", "white"),
            units_per_case=500,
            unit_price=0.021 + pounds * 0.0031,
            unit_lb=0.012 + pounds * 0.0015,
            unit_cubic_in=1.0 + pounds * 0.25,
        )  # fmt: skip
    for label, dims, price in (
        ("Small", "8 x 4.75 x 10.5 in", 0.19),
        ("Medium", "10 x 6.75 x 12 in", 0.24),
        ("Large", "13 x 7 x 17 in", 0.33),
    ):
        yield Spec(
            category="bags",
            name=f"{label} Paper Shopping Bag with Twisted Handles",
            description=f"Paper carry bag with twisted paper handles and a wide flat bottom, {dims}. Carries stacked takeout containers upright for pickup and delivery orders.",
            attributes={"family": "paper-bag", "size": label.lower(), "handles": True, "compostable": True},
            variants=colors("kraft", "white"),
            units_per_case=250,
            unit_price=price,
            unit_lb=0.11,
            unit_cubic_in=9.0,
        )  # fmt: skip
    for label, price in (("Small", 0.028), ("Medium", 0.036), ("Large", 0.047)):
        yield Spec(
            category="bags",
            name=f"{label} Plastic Carryout Bag with Handles",
            description="Thick reusable plastic bag with loop handles. Wipes clean and does not go soggy in the rain.",
            attributes={"family": "plastic-bag", "size": label.lower(), "handles": True},
            variants=colors("white", "black"),
            units_per_case=1000,
            unit_price=price,
            unit_lb=0.012,
            unit_cubic_in=0.6,
        )  # fmt: skip
    rows: list[_Simple] = [
        (
            "Glassine Bakery Bag with Window, 4 x 6 in",
            "Grease-resistant bag with a clear window that shows off cookies, pastries and croissants.",
            {"family": "bakery-bag", "window": True},
            1000,
            0.052,
        ),
        (
            "Dry Wax Paper Pastry Bag, 6 x 7 in",
            "Waxed paper bag for donuts, bagels and muffins; keeps grease off hands and counters.",
            {"family": "bakery-bag", "window": False},
            2000,
            0.024,
        ),
        (
            "Foil-Lined Sandwich Bag, 6 x 8 in",
            "Paper bag with a foil lining that holds heat in, for hot sandwiches, burritos and grilled cheese.",
            {"family": "hot-food-bag", "insulated": True},
            1000,
            0.061,
        ),
        (
            "Paper Bread Bag, 5 x 20 in",
            "Long paper bag for baguettes and sub rolls.",
            {"family": "bakery-bag", "window": False},
            1000,
            0.043,
        ),
    ]
    for name, description, attributes, per_case, price in rows:
        yield Spec(
            "bags", name, description, attributes, colors("white"), per_case, price, 0.01, 0.5
        )


def cutlery() -> Iterator[Spec]:
    materials = {
        "pp": (
            "Medium-Weight Polypropylene",
            1.0,
            False,
            "Flexible medium-weight polypropylene for everyday takeout.",
            ("white", "black"),
        ),
        "ps": (
            "Heavy-Weight Polystyrene",
            1.6,
            False,
            "Rigid heavy-weight polystyrene that will not bend on steak or hard ice cream.",
            ("white", "black", "clear"),
        ),
        "cpla": (
            "Compostable CPLA",
            2.2,
            True,
            "Made from plant-based CPLA; heat-resistant to 185 F and commercially compostable.",
            ("white", "black"),
        ),
        "wood": (
            "Birch Wood",
            1.9,
            True,
            "Smooth, splinter-free birch; compostable and plastic-free.",
            ("natural",),
        ),
    }
    pieces = {"fork": 0.021, "knife": 0.021, "teaspoon": 0.019, "soup spoon": 0.022, "spork": 0.023}
    for (piece, price), (material, m) in combos(pieces.items(), materials.items()):
        yield Spec(
            category="cutlery",
            name=f"{m[0]} {piece.title()}",
            description=f"Disposable {piece}. {m[3]} Bulk-packed, unwrapped.",
            attributes={"family": "cutlery", "piece": piece, "material": material, "compostable": m[2], "wrapped": False},
            variants=colors(*m[4]),
            units_per_case=1000,
            unit_price=price * m[1],
            unit_lb=0.007,
            unit_cubic_in=0.55,
        )  # fmt: skip
    kits = {
        "fork-knife-napkin": "fork, knife and napkin",
        "fork-knife-spoon-napkin": "fork, knife, teaspoon and napkin",
        "full": "fork, knife, teaspoon, napkin, salt and pepper",
    }
    for (kit, contents), (material, m) in combos(kits.items(), list(materials.items())[:3]):
        yield Spec(
            category="cutlery",
            name=f"{m[0]} Cutlery Kit: {contents.title()}",
            description=f"Individually wrapped kit with {contents}. Drop one in every delivery bag; the wrap keeps the utensils clean. {m[3]}",
            attributes={"family": "cutlery-kit", "kit": kit, "material": material, "compostable": m[2], "wrapped": True},
            variants=colors(*m[4][:2]),
            units_per_case=250,
            unit_price=(0.062 + len(contents) * 0.0011) * m[1],
            unit_lb=0.03,
            unit_cubic_in=3.2,
        )  # fmt: skip


def napkins() -> Iterator[Spec]:
    rows: list[_Simple] = [
        (
            "1-Ply Beverage Napkin",
            "Small square napkin for drinks, bar service and pastry counters.",
            {"family": "napkin", "use": "beverage", "ply": 1},
            4000,
            0.0041,
        ),
        (
            "2-Ply Beverage Napkin",
            "Soft two-ply square napkin for cocktails and coffee service.",
            {"family": "napkin", "use": "beverage", "ply": 2},
            3000,
            0.0068,
        ),
        (
            "1-Ply Lunch Napkin",
            "Everyday quarter-fold napkin for counters and takeout bags.",
            {"family": "napkin", "use": "lunch", "ply": 1},
            6000,
            0.0036,
        ),
        (
            "2-Ply Dinner Napkin",
            "Large, absorbent two-ply napkin for table service.",
            {"family": "napkin", "use": "dinner", "ply": 2},
            3000,
            0.0125,
        ),
        (
            "3-Ply Dinner Napkin",
            "Thick three-ply napkin with a cloth-like feel for catering and events.",
            {"family": "napkin", "use": "dinner", "ply": 3},
            2000,
            0.021,
        ),
        (
            "Interfold Dispenser Napkin",
            "Interfolded napkins that come out of a tabletop dispenser one at a time, which cuts waste at self-service stations.",
            {"family": "napkin", "use": "dispenser", "ply": 1},
            6000,
            0.0052,
        ),
    ]
    for name, description, attributes, per_case, price in rows:
        yield Spec(
            "napkins",
            name,
            description,
            attributes,
            colors("white", "kraft"),
            per_case,
            price,
            0.0045,
            0.9,
        )
    yield Spec("napkins", "Individually Wrapped Moist Towelette", "Lemon-scented wet wipe in a sealed packet for ribs, wings and seafood boils.", {"family": "towelette", "wrapped": True}, colors("white"), 1000, 0.031, 0.008, 0.6)  # fmt: skip


def straws_and_stirrers() -> Iterator[Spec]:
    lengths = {
        "7.75 in jumbo": (0.0105, "standard cold cups up to 16 oz"),
        "9 in giant": (0.0135, "tall 20 to 32 oz cups"),
        "9 in extra-wide": (0.021, "bubble tea, smoothies and thick milkshakes"),
    }
    materials = {
        "paper": (
            "Paper",
            1.5,
            True,
            "Three-ply paper that holds up for hours without going soft; plastic-free and compostable.",
            ("white", "black"),
        ),
        "pla": (
            "Compostable PLA",
            1.3,
            True,
            "Looks and feels like plastic but is made from plants; commercially compostable. Cold drinks only.",
            ("clear",),
        ),
        "pp": (
            "Polypropylene",
            1.0,
            False,
            "Classic flexible plastic straw.",
            ("clear", "black", "red"),
        ),
    }
    for (length, (price, use)), (material, m), wrapped in combos(
        lengths.items(), materials.items(), (True, False)
    ):
        yield Spec(
            category="straws-stirrers",
            name=f"{length.title()} {m[0]} Straw, {'Wrapped' if wrapped else 'Unwrapped'}",
            description=f"Straw for {use}. {m[3]} {'Individually paper-wrapped for self-service and delivery.' if wrapped else 'Unwrapped, for dispensers behind the counter.'}",
            attributes={"family": "straw", "length": length, "material": material, "compostable": m[2], "wrapped": wrapped},
            variants=colors(*m[4]),
            units_per_case=4800 if "extra" not in length else 1600,
            unit_price=price * m[1] * (1.2 if wrapped else 1.0),
            unit_lb=0.0018,
            unit_cubic_in=0.22,
        )  # fmt: skip
    rows: list[_Simple] = [
        (
            "5.5 in Wooden Coffee Stirrer",
            "Birch stir stick for small cups; compostable.",
            {"family": "stirrer", "material": "wood", "compostable": True},
            10000,
            0.0026,
        ),
        (
            "7 in Wooden Coffee Stirrer",
            "Long birch stir stick that reaches the bottom of a 16 or 20 oz cup; compostable.",
            {"family": "stirrer", "material": "wood", "compostable": True},
            10000,
            0.0031,
        ),
        (
            "5 in Plastic Sip Stirrer",
            "Thin plastic stirrer that doubles as a sip straw for hot drinks and cocktails.",
            {"family": "stirrer", "material": "pp"},
            10000,
            0.0019,
        ),
    ]
    for name, description, attributes, per_case, price in rows:
        yield Spec("straws-stirrers", name, description, attributes, colors("natural") if "Wooden" in name else colors("black", "red"), per_case, price, 0.0012, 0.12)  # fmt: skip


def wraps_and_gloves() -> Iterator[Spec]:
    wraps: list[_WithVariants] = [
        (
            "12 x 12 in Dry Wax Deli Paper",
            "Pre-cut waxed sheets for wrapping sandwiches, lining baskets and picking up pastries.",
            {"family": "deli-paper"},
            colors("white", "kraft"),
            6000,
            0.0085,
        ),
        (
            "12 x 12 in Checkered Basket Liner",
            "Grease-resistant checkered paper for lining fry baskets and serving trays.",
            {"family": "basket-liner"},
            colors("red", "black", "blue"),
            5000,
            0.013,
        ),
        (
            "14 x 16 in Insulated Foil Sandwich Wrap",
            "Foil laminated to paper; holds heat and grease in for burgers, burritos and breakfast sandwiches.",
            {"family": "foil-wrap", "insulated": True},
            colors("silver"),
            2000,
            0.034,
        ),
        (
            "16 x 24 in Parchment Pan Liner",
            "Silicone-coated parchment sheets that keep baked goods from sticking to a full sheet pan.",
            {"family": "pan-liner"},
            colors("white"),
            1000,
            0.041,
        ),
        (
            "18 in x 500 ft Heavy-Duty Foil Roll",
            "Heavy-gauge aluminum foil roll for covering steam table pans and wrapping hot food.",
            {"family": "foil-roll"},
            colors("silver"),
            1,
            31.5,
        ),
        (
            "18 in x 2000 ft Cling Film Roll",
            "PVC food wrap with a slide cutter, for covering prep containers and trays.",
            {"family": "cling-film"},
            colors("clear"),
            1,
            22.4,
        ),
    ]
    for name, description, attributes, variants, per_case, price in wraps:
        yield Spec("wraps-liners", name, description, attributes, variants, per_case, price, 0.006 if per_case > 1 else 6.5, 0.4 if per_case > 1 else 230.0)  # fmt: skip
    gloves = [
        (
            "Blue Nitrile Gloves, Powder-Free",
            "Strong, latex-free nitrile for raw meat prep and cleaning. Sold in boxes of 100.",
            "nitrile",
            0.064,
        ),
        (
            "Black Nitrile Gloves, Powder-Free",
            "Latex-free black nitrile that hides stains; popular with barbecue and open kitchens. Sold in boxes of 100.",
            "nitrile",
            0.071,
        ),
        (
            "Clear Vinyl Gloves, Powder-Free",
            "Loose-fitting, low-cost vinyl for short tasks like sandwich assembly. Sold in boxes of 100.",
            "vinyl",
            0.034,
        ),
        (
            "Clear Polyethylene Deli Gloves",
            "Very loose, very cheap poly gloves for quick changes on a serving line. Sold in boxes of 500.",
            "poly",
            0.009,
        ),
    ]
    for name, description, material, price in gloves:
        yield Spec("gloves", name, description, {"family": "gloves", "material": material}, sizes("S", "M", "L", "XL"), 1000, price, 0.011, 0.9)  # fmt: skip


def janitorial() -> Iterator[Spec]:
    """A second, unrelated business. It exists so isolation has something to isolate."""
    rows: list[_WithVariants] = [
        (
            "33 Gallon Trash Can Liner, 1.5 mil",
            "Heavy black liner for kitchen and outdoor bins.",
            {"family": "can-liner", "gallons": 33},
            colors("black"),
            100,
            0.21,
        ),
        (
            "45 Gallon Trash Can Liner, 1.5 mil",
            "Heavy liner for large slim bins.",
            {"family": "can-liner", "gallons": 45},
            colors("black", "clear"),
            100,
            0.27,
        ),
        (
            "55 Gallon Drum Liner, 2 mil",
            "Extra-heavy liner for drums and compactors.",
            {"family": "can-liner", "gallons": 55},
            colors("black"),
            50,
            0.44,
        ),
        (
            "Multifold Paper Towel",
            "Folded towels for wall dispensers in restrooms.",
            {"family": "paper-towel"},
            colors("white", "kraft"),
            4000,
            0.0061,
        ),
        (
            "Hardwound Roll Towel, 800 ft",
            "Long roll towel for lever dispensers.",
            {"family": "paper-towel"},
            colors("white", "kraft"),
            6,
            7.9,
        ),
        (
            "2-Ply Jumbo Bath Tissue Roll",
            "High-capacity bath tissue for jumbo dispensers.",
            {"family": "tissue"},
            colors("white"),
            12,
            3.4,
        ),
        (
            "Foaming Hand Soap Refill, 1 L",
            "Mild foaming soap cartridge.",
            {"family": "soap"},
            colors("clear"),
            6,
            8.2,
        ),
        (
            "Neutral Floor Cleaner Concentrate, 1 gal",
            "Low-foam cleaner for daily mopping.",
            {"family": "cleaner"},
            colors("blue"),
            4,
            11.6,
        ),
        (
            "Glass Cleaner, 32 oz Spray",
            "Streak-free cleaner for windows and display cases.",
            {"family": "cleaner"},
            colors("blue"),
            12,
            2.9,
        ),
        (
            "Looped-End Wet Mop Head",
            "Launderable cotton-blend mop head.",
            {"family": "mop"},
            colors("white", "blue"),
            12,
            6.3,
        ),
    ]
    for name, description, attributes, variants, per_case, price in rows:
        yield Spec("janitorial", name, description, attributes, variants, per_case, price, 0.02 if per_case > 20 else 2.0, 1.0 if per_case > 20 else 90.0)  # fmt: skip


PACKAGING: tuple[Callable[[], Iterator[Spec]], ...] = (
    hot_cups, cold_cups, lids, cup_accessories, food_containers, bowls, deli_and_portion,
    bags, cutlery, napkins, straws_and_stirrers, wraps_and_gloves,
)  # fmt: skip
JANITORIAL: tuple[Callable[[], Iterator[Spec]], ...] = (janitorial,)

# --- from a spec to a sellable product -------------------------------------------

_TIERS = ((1, 0.0), (5, 0.03), (10, 0.06), (25, 0.10), (50, 0.14))  # (cases, discount)


def build_catalog(
    tenant_slug: str,
    families: tuple[Callable[[], Iterator[Spec]], ...],
    today: date,
    seed: int = 42,
) -> list[Product]:
    rng = random.Random(seed)
    specs = [spec for family in families for spec in family()]
    numbers = rng.sample(range(1000, 10000), len(specs))
    return [
        _product(tenant_slug, spec, str(number), rng, today)
        for spec, number in zip(specs, numbers, strict=True)
    ]


def _product(tenant_slug: str, spec: Spec, item_number: str, rng: random.Random, today: date) -> Product:  # fmt: skip
    multiple = rng.choice((1, 1, 1, 2, 5))
    minimum = multiple * rng.choice((1, 1, 2))
    lead_time = rng.choice((1, 2, 2, 3, 5, 10))
    case_price = spec.unit_price * spec.units_per_case
    breaks = tuple(
        PriceBreak(max(cases, minimum), Decimal(f"{case_price * (1 - discount):.2f}"))
        for cases, discount in _TIERS
        if cases > minimum or cases == 1
    )
    variants = tuple(_variant(item_number, v, rng, today) for v in spec.variants)

    rules = [f"Sold by the case of {spec.units_per_case:,}."]
    rules.append(f"Minimum order {minimum} case{'s' if minimum > 1 else ''}.")
    if multiple > 1:
        rules.append(f"Must be ordered in multiples of {multiple} cases.")
    if len(variants) > 1:
        rules.append("Variants can be mixed to reach a price break.")
    rules.append(f"Ships in {lead_time} business day{'s' if lead_time > 1 else ''} when in stock.")

    volume = spec.unit_cubic_in * spec.units_per_case
    length = round((volume * 1.4) ** (1 / 3), 1)
    width = round(length * 0.8, 1)
    return Product(
        id=uuid.uuid5(NAMESPACE, f"{tenant_slug}/product/{item_number}"),
        item_number=item_number,
        name=spec.name,
        category=spec.category,
        description=spec.description,
        attributes=spec.attributes,
        ordering_rules=" ".join(rules),
        min_order_cases=minimum,
        order_multiple_cases=multiple,
        lead_time_days=lead_time,
        case_pack=CasePack(
            units_per_case=spec.units_per_case,
            weight_lb=Decimal(f"{spec.unit_lb * spec.units_per_case + 1.5:.1f}"),
            length_in=Decimal(str(length)),
            width_in=Decimal(str(width)),
            height_in=Decimal(f"{volume / (length * width):.1f}"),
        ),
        price_breaks=breaks,
        variants=variants,
    )


def _variant(item_number: str, spec: VariantSpec, rng: random.Random, today: date) -> Variant:
    code, color, size = spec
    roll = rng.random()
    stock = 0 if roll < 0.15 else rng.randint(1, 8) if roll < 0.30 else rng.randint(20, 400)
    restock = today + timedelta(days=rng.randint(5, 30)) if stock == 0 else None
    return Variant(f"{item_number}-{code}", color, size, stock, restock)
