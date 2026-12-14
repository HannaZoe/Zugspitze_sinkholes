"""Build the QGIS mapping project with every co-registered layer, ready to digitise.

Runs in QGIS's own Python, not the uv environment:

    "C:\\Program Files\\QGIS 3.44.8\\bin\\python-qgis-ltr.bat" scripts\\build_mapping_project.py

Paths follow master_thesis.paths (sibling Master_Thesis repo, or THESIS_ROOT),
but without importing the package, which isn't installed in QGIS's Python.
Everything is EPSG:32632 on the common 20 cm grid, i.e. already aligned to the
20250820 reference, so layers can be toggled against each other directly.
Writes Master_Thesis/qgis/projects/kartierung.qgz (relative paths). If the
project already exists, missing layers are NOT added back (Hanna removes what she
does not need): pass layer names or name prefixes as arguments to add those, or
"all". Styles, extent and own layers stay as saved.
The older Zugspitze.qgz is left alone.
The doline point layer (same fields as the polygon layer, auto-numbered id)
and the opening layer (small polygons of the visible dark opening/core of a
doline, mappable in every epoch incl. DOP20 and 2026, see mapping protocol)
are created on first run if they don't exist yet. Every run sorts all layers
into the nested groups of GROUPS (matched by source, so renamed layers keep
their name); layers not listed there go to "9 Sonstiges". Group on/off states
are kept. Multi features (field `multi` = yes) are drawn orange.
"""

import os
import sys
from pathlib import Path

from qgis.core import (
    Qgis,
    QgsApplication,
    QgsCategorizedSymbolRenderer,
    QgsColorRampShader,
    QgsCoordinateReferenceSystem,
    QgsCoordinateTransformContext,
    QgsDefaultValue,
    QgsEditorWidgetSetup,
    QgsField,
    QgsFieldConstraints,
    QgsFields,
    QgsFillSymbol,
    QgsMarkerSymbol,
    QgsPalLayerSettings,
    QgsProject,
    QgsRasterLayer,
    QgsRasterShader,
    QgsRendererCategory,
    QgsSingleBandPseudoColorRenderer,
    QgsSingleSymbolRenderer,
    QgsVectorFileWriter,
    QgsVectorLayer,
    QgsVectorLayerSimpleLabeling,
    QgsWkbTypes,
)
from qgis.PyQt.QtCore import QMetaType, Qt
from qgis.PyQt.QtGui import QColor

ROOT = Path(os.environ.get("THESIS_ROOT", Path(__file__).resolve().parents[2] / "Master_Thesis"))
CO = ROOT / "data" / "interim" / "coregistered_20cm"
OUT = ROOT / "qgis" / "projects" / "kartierung.qgz"
FOOTPRINTS = ROOT / "data" / "processed" / "uav_footprints.gpkg"
PHOTOS = ROOT / "fieldwork" / "field_data" / "field_photos.gpkg"
POLYGONS = ROOT / "data" / "manual" / "sinkhole_polygons.gpkg"
POINTS = ROOT / "data" / "manual" / "sinkhole_points.gpkg"
POINT_LAYER = "Dolinen-Punkte (zu setzen)"
# hand tracings on the multidirectional hillshade: reference for the outline method
TRACINGS = ROOT / "data" / "manual" / "rim_tracings.gpkg"
TRACING_LAYER = "Schummerungs-Umrisse (Referenz)"
SAMPLE_LAYER = "Validierungs-Stichprobe (20 Dolinen)"
CAND_LAYER = "Dolinen-Kandidaten aus dem Gelaende (ohne Punkte)"
ROUND_LAYER = "Vergleich 1. Runde -> final (status)"
TRACING_BASIS = "Schummerung multidirektional Aug 2025 (mean of 6 azimuths)"
OPENINGS = ROOT / "data" / "manual" / "sinkhole_openings.gpkg"
OPENING_LAYER = "Oeffnungen (alle Epochen)"
REF_RIMS = ROOT / "data" / "processed" / "reference_rims_lidar.gpkg"  # make_reference_rims.py
GRID = ROOT / "data" / "manual" / "mapping_grid.gpkg"  # scripts/make_mapping_grid.py
GRID_LAYER = "Suchraster 100 m (done abhaken)"
# Since 2026-12-09 data/manual/ holds the final Aug 2025 re-mapping (LiDAR + RGB,
# scripts/link_remap_ids.py); the first round, incl. its Oct 2024 / Jun 2025 /
# Aug 2026 rims, is archived read-only in data/manual/first_round/.
FIRST = ROOT / "data" / "manual" / "first_round"
FIRST_LAYERS = {  # layer name: (file, layer, subset epoch or None)
    "1. Runde: Dolinen-Punkte": ("sinkhole_points.gpkg", "sinkhole_points", None),
    **{f"1. Runde: Raender {lab}": ("sinkhole_polygons.gpkg", "sinkholes", ep)
       for lab, ep in {"Aug 2025": "2025-08-20", "Okt 2024": "2024-10-25",
                       "Jun 2025": "2025-06-04", "Aug 2026": "2026-08-27"}.items()},
    "1. Runde: Oeffnungen": ("sinkhole_openings.gpkg", "openings", None),
    "1. Runde: Suchraster": ("mapping_grid.gpkg", "grid", None),
}  # fmt: skip
FIRST_COLOR = QColor(130, 130, 130)
SUB_PIT = {"color": "0,0,0,0", "outline_color": "230,30,30", "outline_width": "0.3",
           "outline_style": "dot"}  # fmt: skip
LIDAR_ONLY = "LiDAR hillshade"  # rims north of the ortho coverage
ROUNDS = ROOT / "data" / "processed" / "review" / "mapping_rounds_20250820.gpkg"
DROPPED_LAYERS = ["DOP 2003-09-04"]  # epoch dropped 2026-12-06
# LiDAR change detection (lidar_change_detection.py): pair label -> file suffix
CHANGE = ROOT / "data" / "processed" / "change_lidar"
CHANGE_PAIRS = {"Okt 2024 -> Aug 2025": "20250820_20241025",
                "Jun 2025 -> Aug 2025": "20250820_20250604",
                "Okt 2024 -> Jun 2025": "20250604_20241025"}  # fmt: skip
CHANGE_CLASSES = [(1, "200,200,200", "nicht beobachtbar (Schnee / kein Ortho)"),
                  (2, "245,245,245", "keine nachweisbare Aenderung"),
                  (3, "214,96,77", "signifikanter Verlust"),
                  (4, "33,102,172", "signifikanter Gewinn")]  # fmt: skip
GONE = ["/data/manual/lidar_remap/"]  # sources removed from the project (layers dropped)


def first_src(file: str, layer: str, ep: str | None) -> str:
    sub = f"|subset=\"epoch\" = '{ep}'" if ep else ""
    return f"{FIRST / file}|layername={layer}{sub}"


LIDAR_SOURCE = "UAV RGB + LiDAR hillshade"
EPOCH_SOURCE = {"2026-08-27": "UAV RGB (Mavic 3M)"}  # rim source per epoch, else LIDAR_SOURCE
UAV_EPOCHS = ["2024-10-25", "2025-06-04", "2025-08-20", "2026-08-27"]
REF_EPOCH = "2025-08-20"  # Aug 2025 reference inventory
DOP_EPOCHS = ["2006-07-02", "2009-09-01", "2012-07-27", "2015-07-01",
              "2018-09-11", "2020-07-08", "2022-06-12", "2024-07-30"]  # fmt: skip
# snow masks per image epoch (make_snow_masks.py), polygons; label -> layer date
SNOW = ROOT / "data" / "processed" / "snow" / "snow_masks.gpkg"
SNOW_EPOCHS = {"Okt 2024": "20241025", "Jun 2025": "20250604", "Aug 2025": "20250820",
               "Aug 2026": "20260827", **{f"DOP {d[:4]}": d.replace("-", "")
                                          for d in DOP_EPOCHS}}  # fmt: skip
DEPR = ROOT / "data" / "processed" / "depressions"
REVIEW = ROOT / "data" / "processed" / "mapping_review.gpkg"
CHECK = ROOT / "data" / "processed" / "review"  # outline prototype and checks
GLACIAL = ROOT / "data" / "processed" / "glacial"
DGK_VEC = ROOT / "data" / "processed" / "geology" / "dgk25_vector.gpkg"  # clipped copy
# layers whose file moved: old source -> new source (applied to the saved project).
# The epoch rim layers were moved once (2026-12-09) and are not listed: the main
# file has those epochs again since 2026-12-14.
RELOCATE = {
    f"{ROOT / 'data' / 'raw' / 'dgk25' / 'dgk25_vector.gpkg'}|layername=units":
        f"{DGK_VEC}|layername=units",
    f"{ROOT / 'data' / 'raw' / 'dgk25' / 'dgk25_vector.gpkg'}|layername=faults":
        f"{DGK_VEC}|layername=faults",
}  # fmt: skip
UNITS_LAYER = "Gesteinseinheiten dGK25 (vektorisiert)"
FAULTS_LAYER = "Stoerungen dGK25 (vektorisiert)"
# unit -> fill colour (bedrock warm, Quaternary cover cool)
UNIT_COLOURS = {
    "Wettersteinkalk": "215,120,100",
    "Moräne (Till), holozän": "120,170,230",
    "Lokalmoräne (Till), würmzeitlich": "150,120,210",
    "Hangschutt, pleistozän bis holozän": "120,200,150",
    "Hangschutt, blockreich, pleistozän bis holozän": "90,160,110",
    "Murablagerung, pleistozän bis holozän": "230,200,90",
}
# doline type classes (docs/mapping_protocol.md), dropdown in point + polygon layer
# type while mapping: only cave yes/no (2026-12-06); everything else is classified
# later from the mapped data. The former labels are kept in the hidden type_old.
CAVE = {"CheckedState": "cave", "UncheckedState": "no cave"}
YES_NO = {"CheckedState": "yes", "UncheckedState": "no"}
SOURCES = [
    "UAV RGB + LiDAR hillshade",
    "UAV RGB (Mavic 3M)",
    "UAV RGB",
    "DOP20",
    "field",
    LIDAR_ONLY,
]
# not filled while mapping: kept in the files, hidden in the forms
HIDDEN = ["fid", "genesis", "type_old", "type_basis", "year"]
# confidence 1-3 (1 = best). Points: is it a sinkhole at all? Rims/openings: how
# well is the extent (outline) known?
CONFIDENCE_POINTS = {
    "1 high: clearly a closed depression (LiDAR and image, or field)": 1,
    "2 medium: probably a depression, one source ambiguous": 2,
    "3 low: candidate only (shadow, shallow hollow, snow)": 3,
}
CONFIDENCE_EXTENT = {
    "1 high: outline traceable along the whole perimeter": 1,
    "2 medium: outline clear for most of it, rest interpolated": 2,
    "3 low: outline mostly approximate": 3,
}
MULTI_EPOCH = {"snow": ["none", "partial", "filled"], "changed": ["no", "yes", "n.a."]}
# one filtered, editable layer per epoch of the same polygon file (other epochs:
# copies of the final Aug 2025 rims, make_epoch_copies.py, 2026-12-14)
EPOCH_LAYERS = {"Okt 2024": "2024-10-25", "Jun 2025": "2025-06-04",
                "Aug 2025 (Referenz)": "2025-08-20", "Aug 2026": "2026-08-27"}  # fmt: skip
# openings: one filtered layer per epoch being mapped (add epochs when they are due)
OPENING_EPOCHS = {"Aug 2025": "2025-08-20"}
# LfU Bayern digital geological map 1:25,000 (WMS, CC BY 4.0): "wms:<layer>" paths
DGK25 = "https://www.lfu.bayern.de/gdi/wms/geologie/dgk25?"
WMS_OPACITY = {"geoleinheit_dgk25": 0.45, "dgk25_raster": 0.6}
# closed-depression outlines per depth level: level -> (colour, width)
DEPR_STYLE = {0.1: ("0,220,255", "0.3"), 0.3: ("0,120,255", "0.5"), 1.0: ("0,0,160", "0.7")}
PHOTO_LAYER = "Feldfotos (Maus drauf = Foto)"
# hover tip: the photo itself; paths in the layer are relative to the project folder
PHOTO_TIP = (
    '<img src="file:///[% @project_folder || \'/\' || "photo" %]" width="420"/>'
    '<br/>[% "label" %] ([% "source" %])'
)
# polygon layers drawn as outline only: layer name -> outline colour
OUTLINES = {
    "Prototyp: Rand automatisch (Knick)": "0,200,255",
    "Prototyp: geschlossene Kontur (pro Punkt)": "0,60,255",
    "LiDAR-Senken ohne Rand (Kandidaten)": "255,140,0",
    "Umriss groesste Befliegung (Aug 2026 3M)": "0,0,0",
    "Umrisse aller Fluege": "120,120,120",
    "Dolinen-Polygone (zu digitalisieren)": "230,30,30",
    "Tiefe Senken ohne Punkt (> 1 m)": "255,0,255",
    **{f"Polygone {label}": "230,30,30" for label in EPOCH_LAYERS},
    "Gletscher Kleine Eiszeit (max., Rekonstruktion)": "0,90,200",
    "Gletscher 1892": "0,170,255",
    "Gletscher 1949-2025": "150,210,255",
    "1. Runde: entfallene Raender": "255,0,0",
}
# review points: name -> marker colour
REVIEW_POINTS = {
    "Punkte ohne Senke (> 5 m)": "255,140,0",
    "Alte Punkte ohne Treffer (> 10 m)": "0,200,0",
    "Feld-Dolinen > 5 m vom naechsten Rand": "0,255,255",
}

# LiDAR epochs: (label, file date, suffix for the snow-covered June flight)
LIDAR = [("Aug 2025", "20250820", ""), ("Okt 2024", "20241025", ""),
         ("Jun 2025", "20250604", " (Schnee!)")]  # fmt: skip
HS = CO / "hillshade"
GLAC = GLACIAL / "glacier_outlines.gpkg"


def lidar_group(lab: str, ep: str, snow: str) -> list:
    """One subgroup per LiDAR epoch: outlines on top, then the shape rasters."""
    layers = [
        (
            f"Referenzkontur LiDAR {lab}{snow} (pro Punkt)",
            f"{REF_RIMS}|layername={ep}",
            ep == "20250820",
        ),
        (
            f"Senkenkonturen {lab}{snow}",
            f"{DEPR / 'depressions.gpkg'}|layername={ep}",
            ep == "20250820",
        ),
        (
            f"Schummerung multidirektional {lab}",
            HS / f"{ep}_terra_ppk_lidar_dsm_hillshade_multi.tif",
            False,
        ),
        (f"Neigung {lab} [Grad]", HS / f"{ep}_terra_ppk_lidar_dsm_slope.tif", False),
        (f"{lab} LiDAR", HS / f"{ep}_terra_ppk_lidar_dsm_hillshade.tif", ep == "20250820"),
    ]
    if ep == "20250820":
        layers.insert(2, ("Senkentiefe Aug 2025 [m]", DEPR / "20250820_depth.tif", False))
    return layers


# (group path, [(layer name, path, visible)]), top of the legend first. "/" nests
# groups. Layers are matched by source (Hanna renames layers) and moved to their
# group on every run; layers not listed here end up in "9 Sonstiges".
GROUPS = [
    ("0 Pruefung Neukartierung (Aug 2025)", [
        ("1. Runde: entfallene Raender", f"{ROUNDS}|layername=dropped", False),
    ]),
    ("7 Archiv: Umriss-Methode (Aug 2025)", [
        (TRACING_LAYER, f"{TRACINGS}|layername=tracings", False),
        (SAMPLE_LAYER, f"{TRACINGS}|layername=validation_sample", False),
        ("Feld-Dolinen ohne kartierten Rand",
         f"{CHECK / 'field_dolines_unmapped.gpkg'}|layername=field_dolines_unmapped", False),
        ("Prototyp: Rand automatisch (Knick)",
         f"{CHECK / 'outline_prototype_20250820.gpkg'}|layername=rim_auto", False),
        ("Prototyp: geschlossene Kontur (pro Punkt)",
         f"{CHECK / 'outline_prototype_20250820.gpkg'}|layername=closed_auto", False),
        ("Prototyp: Profilstrahlen",
         f"{CHECK / 'outline_prototype_20250820.gpkg'}|layername=rays", False),
        ("LiDAR-Senken ohne Rand (Kandidaten)",
         f"{CHECK / 'rim_vs_lidar_20250820.gpkg'}|layername=candidates", False),
        ("Hand-Rand vs LiDAR (Attribut case)",
         f"{CHECK / 'rim_vs_lidar_20250820.gpkg'}|layername=rims", False),
    ]),
    ("1 Kartierung/Inventar (Punkte, Oeffnungen)", [
        (POINT_LAYER, f"{POINTS}|layername=sinkhole_points", True),
        (OPENING_LAYER, f"{OPENINGS}|layername=openings", True),
    ]),
    ("1 Kartierung/Oeffnungen pro Epoche", [
        (f"Oeffnungen {label}", f"{OPENINGS}|layername=openings|subset=\"epoch\" = '{ep}'", True)
        for label, ep in OPENING_EPOCHS.items()
    ]),
    ("1 Kartierung/Raender pro Epoche", [
        (f"Polygone {label}", f"{POLYGONS}|layername=sinkholes|subset=\"epoch\" = '{ep}'",
         ep == "2025-08-20")
        for label, ep in EPOCH_LAYERS.items()
    ]),
    ("1 Kartierung/Suchraster", [(GRID_LAYER, f"{GRID}|layername=grid", True)]),
    ("2 Feld und Altdaten", [
        ("Feldpunkte Aug 2026",
         str(ROOT / "fieldwork/field_data/fieldwork_annotations.gpkg"), True),
        (PHOTO_LAYER, f"{PHOTOS}|layername=field_photos", True),
        ("Dolinenpunkte (Sinkholes.shp)", str(ROOT / "data/manual/Sinkholes.shp"), True),
        ("Verdachtsflaechen", str(ROOT / "data/manual/Suspicious_Areas.shp"), False),
    ]),
    *[(f"3 LiDAR-Form (UAV)/{lab}{snow}", lidar_group(lab, ep, snow))
      for lab, ep, snow in LIDAR],
    ("4 Bilder/Drohnen-Orthos", [
        ("Aug 2025 RGB (Referenz)", CO / "20250820_terra_ppk_rgb_om.tif", True),
        ("Okt 2024 RGB", CO / "20241025_terra_ppk_rgb_om.tif", False),
        ("Jun 2025 RGB (Schnee!)", CO / "20250604_terra_ppk_rgb_om.tif", False),
        ("Aug 2026 RGB (3M)",
         CO / "20260827_terra_rtk_rgb_om_20cm_local_coregistration.tif", False),
        ("Aug 2026 Thermal (3T)",
         CO / "20260827_terra_rtk_thermal_ir_om_20cm_local_coregistration.tif", False),
    ]),
    ("4 Bilder/Historische DOP20", [
        (f"DOP {d}", CO / f"bavaria_dop20_{d}.tif", False) for d in DOP_EPOCHS[::-1]
    ]),
    ("5 Kontext/Geologie dGK25 (LfU Bayern, CC BY 4.0)", [
        (FAULTS_LAYER, f"{DGK_VEC}|layername=faults", True),
        (UNITS_LAYER, f"{DGK_VEC}|layername=units", False),
        ("Stoerungen / Strukturlinien (dGK25)", "wms:strukturln_dgk25", True),
        ("Geologische Einheiten (dGK25)", "wms:geoleinheit_dgk25", False),
        ("GK25 gescannt mit Kuerzeln", "wms:dgk25_raster", False),
    ]),
    ("5 Kontext/Gletscher und Glazialmorphologie", [
        ("Gletscher Kleine Eiszeit (max., Rekonstruktion)",
         f"{GLAC}|layername=outlines|subset=\"year\" = 1850", True),
        ("Gletscher 1892", f"{GLAC}|layername=outlines|subset=\"year\" = 1892", True),
        ("Gletscher 1949-2025", f"{GLAC}|layername=outlines|subset=\"year\" >= 1949", False),
        ("Lokales Relief DGM1 (Waelle rot, Senken blau)", GLACIAL / "lrm.tif", False),
        ("Schummerung DGM1 multidirektional (gross)", GLACIAL / "hillshade_multi.tif", False),
        ("DGM1", HS / "bavaria_dgm1_hillshade.tif", False),
    ]),
    ("5 Kontext/Datenqualitaet und Flugumrisse", [
        ("Umriss groesste Befliegung (Aug 2026 3M)", f"{FOOTPRINTS}|layername=largest", True),
        ("Umrisse aller Fluege", f"{FOOTPRINTS}|layername=footprints", False),
        ("LoD95 Jun -> Aug 2025 [m]",
         ROOT / "data/processed/uncertainty_1m/lod95_20250820_20250604.tif", False),
        ("LoD95 Okt 2024 -> Aug 2025 [m]",
         ROOT / "data/processed/uncertainty_1m/lod95_20250820_20241025.tif", False),
    ]),
    ("5 Kontext/Schnee (Maske pro Bild)", [
        (f"Schnee {lab}", f"{SNOW}|layername=snow_{d}", False) for lab, d in SNOW_EPOCHS.items()
    ]),
    ("5 Kontext/LiDAR-Aenderung (Klassen, Dolinen)", [
        *[(f"Aenderung pro Doline {lab}", f"{CHANGE / 'lidar_change.gpkg'}|layername=dolines_{sfx}",
           False) for lab, sfx in CHANGE_PAIRS.items()],
        *[(f"Aenderungsklassen {lab}", CHANGE / f"class_{sfx}.tif", False)
          for lab, sfx in CHANGE_PAIRS.items()],
    ]),
    ("6 Erste Kartierung (Archiv, nur lesen)", [
        (name, first_src(*spec), False) for name, spec in FIRST_LAYERS.items()
    ]),
]  # fmt: skip
EXPANDED = {"1 Kartierung", "1 Kartierung/Inventar (Punkte, Oeffnungen)",
            "1 Kartierung/Raender pro Epoche", "1 Kartierung/Oeffnungen pro Epoche",
            "3 LiDAR-Form (UAV)",
            "3 LiDAR-Form (UAV)/Aug 2025", "4 Bilder", "4 Bilder/Drohnen-Orthos"}  # fmt: skip
OTHER = "9 Sonstiges (nicht im Builder)"
# new groups that start unticked
OFF = {"Gletscher und Glazialmorphologie", "6 Erste Kartierung (Archiv, nur lesen)",
       "7 Archiv: Umriss-Methode (Aug 2025)"}  # fmt: skip


def setup_photos(layer: QgsVectorLayer) -> None:
    """Show the linked image on hover (map tip) and in the identify/attribute form."""
    layer.renderer().setSymbol(QgsMarkerSymbol.createSimple({
        "name": "square", "color": "255,160,0", "outline_color": "0,0,0", "size": "2.6",
    }))  # fmt: skip
    layer.setEditorWidgetSetup(layer.fields().indexOf("photo"), QgsEditorWidgetSetup(
        "ExternalResource", {"DocumentViewer": 1, "RelativeStorage": 1, "FileWidget": True},
    ))  # fmt: skip
    layer.setMapTipTemplate(PHOTO_TIP)
    layer.setMapTipsEnabled(True)


def ensure_point_layer() -> None:
    """Create the doline point layer with the polygon layer's fields, if missing."""
    if POINTS.exists():
        return
    polys = QgsVectorLayer(f"{POLYGONS}|layername=sinkholes", "p", "ogr")
    opts = QgsVectorFileWriter.SaveVectorOptions()
    opts.driverName, opts.layerName = "GPKG", "sinkhole_points"
    writer = QgsVectorFileWriter.create(
        str(POINTS), polys.fields(), QgsWkbTypes.Point,
        QgsCoordinateReferenceSystem("EPSG:32632"), QgsCoordinateTransformContext(), opts,
    )  # fmt: skip
    del writer  # flushes and closes the file
    print(f"  created {POINTS}")


def ensure_openings_layer() -> None:
    """Small polygons of visible openings, one per doline and epoch (all epochs)."""
    if OPENINGS.exists():
        return
    fields = QgsFields()
    for name, kind in [("id", QMetaType.Type.Int), ("epoch", QMetaType.Type.QString),
                       ("year", QMetaType.Type.Int), ("source", QMetaType.Type.QString),
                       ("notes", QMetaType.Type.QString)]:  # fmt: skip
        fields.append(QgsField(name, kind))
    opts = QgsVectorFileWriter.SaveVectorOptions()
    opts.driverName, opts.layerName = "GPKG", "openings"
    writer = QgsVectorFileWriter.create(
        str(OPENINGS), fields, QgsWkbTypes.Polygon,
        QgsCoordinateReferenceSystem("EPSG:32632"), QgsCoordinateTransformContext(), opts,
    )  # fmt: skip
    del writer
    print(f"  created {OPENINGS}")


def setup_openings(layer: QgsVectorLayer) -> None:
    """Dark fill, yellow edge; epoch dropdown remembers the last value; id, year and
    source fill themselves (nearest doline point within 20 m, year from epoch)."""
    layer.renderer().setSymbol(QgsFillSymbol.createSimple({
        "color": "0,0,0,90", "outline_color": "255,220,0", "outline_width": "0.5",
    }))  # fmt: skip
    f = layer.fields().indexOf
    epochs = UAV_EPOCHS + DOP_EPOCHS
    layer.setEditorWidgetSetup(f("epoch"), QgsEditorWidgetSetup(
        "ValueMap", {"map": [{e: e} for e in epochs]}))  # fmt: skip
    cfg = layer.editFormConfig()
    try:
        cfg.setReuseLastValuePolicy(
            f("epoch"), Qgis.AttributeFormReuseLastValuePolicy.AllowedDefaultOn
        )
    except AttributeError:  # older QGIS
        cfg.setReuseLastValue(f("epoch"), True)
    layer.setEditFormConfig(cfg)
    layer.setDefaultValueDefinition(
        f("id"),
        QgsDefaultValue(
            "array_first(overlay_nearest('Dolinen-Punkte', \"id\", limit:=1, max_distance:=20))"
        ),
    )
    layer.setDefaultValueDefinition(f("year"), QgsDefaultValue('to_int(left("epoch", 4))', True))
    uav = ", ".join(f"'{e}'" for e in UAV_EPOCHS)
    layer.setDefaultValueDefinition(
        f("source"), QgsDefaultValue(f"if(\"epoch\" IN ({uav}), 'UAV RGB', 'DOP20')", True)
    )


def setup_reference(layer: QgsVectorLayer) -> None:
    """LiDAR-only reference outline per point: magenta dashes, id label, read-only."""
    layer.renderer().setSymbol(QgsFillSymbol.createSimple({
        "color": "0,0,0,0", "outline_color": "255,0,200", "outline_width": "0.5",
        "outline_style": "dash",
    }))  # fmt: skip
    label = QgsPalLayerSettings()
    label.fieldName = "id"
    fmt = label.format()
    fmt.setColor(QColor(255, 0, 200))
    label.setFormat(fmt)
    layer.setLabeling(QgsVectorLayerSimpleLabeling(label))
    layer.setLabelsEnabled(False)
    layer.setReadOnly(True)


def setup_tracings(layer: QgsVectorLayer) -> None:
    """Hillshade tracings: yellow outline, id label."""
    layer.renderer().setSymbol(QgsFillSymbol.createSimple(
        {"color": "0,0,0,0", "outline_color": "255,220,0", "outline_width": "0.6"}))  # fmt: skip
    label = QgsPalLayerSettings()
    label.fieldName = "id"
    fmt = label.format()
    fmt.setColor(QColor(255, 220, 0))
    label.setFormat(fmt)
    layer.setLabeling(QgsVectorLayerSimpleLabeling(label))
    layer.setLabelsEnabled(True)


def setup_sample(layer: QgsVectorLayer) -> None:
    """Validation sample: yellow diamonds labelled 'order: id' (work through in order)."""
    layer.renderer().setSymbol(QgsMarkerSymbol.createSimple({
        "name": "diamond", "color": "0,0,0,0", "outline_color": "255,220,0",
        "outline_width": "0.6", "size": "5",
    }))  # fmt: skip
    label = QgsPalLayerSettings()
    label.isExpression = True
    label.fieldName = '"order" || \': \' || "id"'
    fmt = label.format()
    fmt.setColor(QColor(255, 220, 0))
    fmt.setSize(12)
    label.setFormat(fmt)
    layer.setLabeling(QgsVectorLayerSimpleLabeling(label))
    layer.setLabelsEnabled(True)
    layer.setReadOnly(True)


def setup_first(layer: QgsVectorLayer) -> None:
    """First-round layers (archive): grey, read-only, so nothing lands there by mistake."""
    src = layer.source().lower()
    if src.endswith("layername=grid"):
        setup_grid(layer)
    elif src.endswith("layername=sinkhole_points"):
        setup_points(layer)
        layer.renderer().symbol().setColor(FIRST_COLOR)
    elif "layername=openings" in src:
        setup_openings(layer)
        layer.renderer().symbol().symbolLayer(0).setStrokeColor(FIRST_COLOR)
    else:
        rim = {"color": "0,0,0,0", "outline_color": "130,130,130", "outline_width": "0.5",
               "outline_style": "dash"}  # fmt: skip
        layer.setRenderer(QgsSingleSymbolRenderer(QgsFillSymbol.createSimple(rim)))
    layer.setReadOnly(True)


def setup_rounds(layer: QgsVectorLayer) -> None:
    """Final rims coloured by their status against the first round (outline only)."""
    colours = {"same": "120,120,120", "new": "0,200,80", "merged": "255,140,0",
               "split": "0,150,255"}  # fmt: skip
    cats = [QgsRendererCategory(k, QgsFillSymbol.createSimple(
        {"color": "0,0,0,0", "outline_color": c, "outline_width": "0.7"}), k)
        for k, c in colours.items()]  # fmt: skip
    layer.setRenderer(QgsCategorizedSymbolRenderer("status", cats))
    layer.setReadOnly(True)


def setup_change_classes(layer: QgsRasterLayer) -> None:
    """Change classes as a palette; 0 (no data) transparent."""
    from qgis.core import QgsPalettedRasterRenderer

    classes = [QgsPalettedRasterRenderer.Class(v, QColor(*map(int, c.split(","))), lab)
               for v, c, lab in CHANGE_CLASSES]  # fmt: skip
    layer.setRenderer(QgsPalettedRasterRenderer(layer.dataProvider(), 1, classes))


def setup_candidates(layer: QgsVectorLayer) -> None:
    """Terrain-only candidates (doline_candidates.py): 'deutlich' solid green, 'moeglich'
    thin dashed and switched off (mostly karren and gaps; tick it on in the legend)."""
    from qgis.core import QgsRuleBasedRenderer

    root = QgsRuleBasedRenderer.Rule(None)
    for cls, width, style, on in [("deutlich", "0.5", "solid", True),
                                  ("moeglich", "0.3", "dash", False)]:  # fmt: skip
        sym = QgsFillSymbol.createSimple(
            {"color": "0,0,0,0", "outline_color": "0,200,80", "outline_width": width,
             "outline_style": style})  # fmt: skip
        rule = QgsRuleBasedRenderer.Rule(sym, 0, 0, f"\"class\" = '{cls}'", cls)
        rule.setActive(on)
        root.appendChild(rule)
    layer.setRenderer(QgsRuleBasedRenderer(root))
    layer.setReadOnly(True)


def setup_grid(layer: QgsVectorLayer) -> None:
    """Outline cells labelled with their number; ticked cells (done = 1) greyed out."""
    from qgis.core import QgsRuleBasedRenderer

    todo = QgsFillSymbol.createSimple(
        {"color": "0,0,0,0", "outline_color": "0,90,255", "outline_width": "0.5"}
    )
    done = QgsFillSymbol.createSimple(
        {"color": "120,120,120,110", "outline_color": "0,90,255", "outline_width": "0.3"}
    )
    root = QgsRuleBasedRenderer.Rule(None)
    for sym, expr, lab in [(done, '"done" = 1', "done"), (todo, 'coalesce("done", 0) = 0', "open")]:
        root.appendChild(QgsRuleBasedRenderer.Rule(sym, 0, 0, expr, lab))
    layer.setRenderer(QgsRuleBasedRenderer(root))
    label = QgsPalLayerSettings()
    label.fieldName = "cell"
    fmt = label.format()
    fmt.setColor(QColor(0, 90, 255))
    fmt.setSize(14)
    label.setFormat(fmt)
    layer.setLabeling(QgsVectorLayerSimpleLabeling(label))
    layer.setLabelsEnabled(True)
    layer.setEditorWidgetSetup(layer.fields().indexOf("done"), QgsEditorWidgetSetup(
        "CheckBox", {"CheckedState": "1", "UncheckedState": "0"}))  # fmt: skip


def setup_defaults(project: QgsProject) -> None:
    """Default values on every run, so new features land in the right epoch.

    A feature drawn in a per-epoch layer without its epoch would drop out of the
    layer's filter on saving. Points: Aug 2025. Per-epoch rims: their epoch,
    year, source and the id of the nearest doline point (20 m). Openings: epoch
    dropdown without the dropped DOP 2003."""
    near_id = "array_first(overlay_nearest('Dolinen-Punkte', \"id\", limit:=1, max_distance:=20))"

    def layer_id(path) -> str | None:  # by id, so renaming the layer does not break defaults
        p = str(path).replace("\\", "/").lower()
        return next((lyr.id() for lyr in project.mapLayers().values()
                     if lyr.source().replace("\\", "/").lower().startswith(p)), None)  # fmt: skip

    points = layer_id(POINTS) or "Dolinen-Punkte"
    # a rim takes the id of the point inside it (several inside: the first), else the nearest
    rim_id = f"coalesce(array_first(overlay_contains('{points}', \"id\")), {near_id})"
    for layer in project.mapLayers().values():
        if layer.type() != 0:
            continue
        src = layer.source().replace("\\", "/").lower()
        f = layer.fields().indexOf
        values = {}
        if src.startswith(str(POINTS).replace("\\", "/").lower()):
            values = {"epoch": "'2025-08-20'", "year": "2025", "source": f"'{LIDAR_SOURCE}'"}
        elif src.startswith(str(POLYGONS).replace("\\", "/").lower()):
            ep = next((e for e in UAV_EPOCHS if e in layer.subsetString()), None)
            if ep:
                source = EPOCH_SOURCE.get(ep, LIDAR_SOURCE)
                values = {"epoch": f"'{ep}'", "year": ep[:4], "source": f"'{source}'"}
                values["id"] = rim_id
                if ep == REF_EPOCH:  # snow-free reference, nothing to compare against
                    values.update(snow="'none'", changed="'n.a.'")
        elif src.startswith(str(OPENINGS).replace("\\", "/").lower()) and layer.subsetString():
            ep = next((e for e in UAV_EPOCHS + DOP_EPOCHS if e in layer.subsetString()), None)
            source = "DOP20" if ep in DOP_EPOCHS else EPOCH_SOURCE.get(ep, "UAV RGB")
            # id of the same-epoch rim the opening lies in, else the nearest point
            rim = next((f"Polygone {lab}" for lab, e in EPOCH_LAYERS.items() if e == ep), None)
            in_rim = f"array_first(overlay_intersects('{rim}', \"id\"))" if rim else "NULL"
            values = {"epoch": f"'{ep}'", "year": ep[:4], "source": f"'{source}'",
                      "id": f"coalesce({in_rim}, {near_id})"}  # fmt: skip
            idx = f("confidence")  # soft reminder: the form warns when it is left empty
            layer.setFieldConstraint(idx, QgsFieldConstraints.ConstraintNotNull,
                                     QgsFieldConstraints.ConstraintStrengthSoft)  # fmt: skip
        elif src.startswith(f"{TRACINGS}|layername=tracings".replace("\\", "/").lower()):
            values = {"id": near_id, "epoch": "'2025-08-20'",
                      "traced": "format_date(now(), 'yyyy-MM-dd')",
                      "basis": f"'{TRACING_BASIS}'"}  # fmt: skip
        elif layer.name() == OPENING_LAYER:
            layer.setEditorWidgetSetup(f("epoch"), QgsEditorWidgetSetup(
                "ValueMap", {"map": [{e: e} for e in UAV_EPOCHS + DOP_EPOCHS]}))  # fmt: skip
        for field, expr in values.items():
            if f(field) >= 0:
                layer.setDefaultValueDefinition(f(field), QgsDefaultValue(expr))


def setup_slope(layer: QgsRasterLayer) -> None:
    """Flat white, the break around 25-35 deg yellow-orange, walls dark red."""
    ramp = QgsColorRampShader(0, 90, None, QgsColorRampShader.Interpolated)
    ramp.setColorRampItemList([
        QgsColorRampShader.ColorRampItem(10, QColor(255, 255, 255, 0), "< 10"),
        QgsColorRampShader.ColorRampItem(25, QColor(255, 237, 160), "25"),
        QgsColorRampShader.ColorRampItem(35, QColor(253, 141, 60), "35"),
        QgsColorRampShader.ColorRampItem(50, QColor(189, 0, 38), "50"),
        QgsColorRampShader.ColorRampItem(90, QColor(80, 0, 20), "90"),
    ])  # fmt: skip
    shader = QgsRasterShader()
    shader.setRasterShaderFunction(ramp)
    layer.setRenderer(QgsSingleBandPseudoColorRenderer(layer.dataProvider(), 1, shader))
    layer.renderer().setOpacity(0.7)


def setup_points(layer: QgsVectorLayer) -> None:
    """Red dots labelled with their id; id numbers itself (max + 1)."""
    layer.renderer().setSymbol(QgsMarkerSymbol.createSimple({
        "name": "circle", "color": "230,30,30", "outline_color": "255,255,255", "size": "2.4",
    }))  # fmt: skip
    idx = layer.fields().indexOf("id")
    layer.setDefaultValueDefinition(idx, QgsDefaultValue('coalesce(maximum("id"), 0) + 1'))
    label = QgsPalLayerSettings()
    label.fieldName = "id"
    fmt = label.format()
    fmt.setColor(QColor("yellow"))
    fmt.buffer().setEnabled(True)
    label.setFormat(fmt)
    layer.setLabeling(QgsVectorLayerSimpleLabeling(label))
    layer.setLabelsEnabled(True)


def setup_units(layer: QgsVectorLayer) -> None:
    """Semi-transparent fills by unit, labelled with the dGK25 short code."""
    cats = [
        QgsRendererCategory(
            unit,
            QgsFillSymbol.createSimple(
                {
                    "color": col + ",90",
                    "outline_color": col,
                    "outline_width": "0.4",
                }
            ),
            unit,
        )  # fmt: skip
        for unit, col in UNIT_COLOURS.items()
    ]
    layer.setRenderer(QgsCategorizedSymbolRenderer("unit", cats))


def setup_faults(layer: QgsVectorLayer) -> None:
    """Proven faults solid, inferred dashed."""
    from qgis.core import QgsLineSymbol

    cats = [
        QgsRendererCategory(kind, QgsLineSymbol.createSimple({
            "line_color": "40,20,20", "line_width": "0.7", "line_style": style,
        }), label)  # fmt: skip
        for kind, style, label in [("fault, proven", "solid", "Fault, proven"),
                                   ("fault, inferred", "dash", "Fault, inferred")]
    ]  # fmt: skip
    layer.setRenderer(QgsCategorizedSymbolRenderer("type", cats))


def setup_lrm(layer: QgsRasterLayer) -> None:
    """Diverging blue-white-red, +-2 m, semi-transparent over a hillshade."""
    ramp = QgsColorRampShader(-2, 2, None, QgsColorRampShader.Interpolated)
    ramp.setColorRampItemList([
        QgsColorRampShader.ColorRampItem(-2, QColor(33, 102, 172), "-2 m (Senke)"),
        QgsColorRampShader.ColorRampItem(0, QColor(247, 247, 247), "0"),
        QgsColorRampShader.ColorRampItem(2, QColor(178, 24, 43), "+2 m (Wall)"),
    ])  # fmt: skip
    shader = QgsRasterShader()
    shader.setRasterShaderFunction(ramp)
    layer.setRenderer(QgsSingleBandPseudoColorRenderer(layer.dataProvider(), 1, shader))
    layer.renderer().setOpacity(0.6)


def setup_depressions(layer) -> None:
    if isinstance(layer, QgsRasterLayer):  # depth: transparent at 0, dark blue at 2 m
        ramp = QgsColorRampShader(0, 2, None, QgsColorRampShader.Interpolated)
        ramp.setColorRampItemList([
            QgsColorRampShader.ColorRampItem(0.05, QColor(255, 255, 255, 0), "0"),
            QgsColorRampShader.ColorRampItem(0.3, QColor(120, 190, 255, 160), "0.3"),
            QgsColorRampShader.ColorRampItem(2.0, QColor(0, 0, 140, 220), "2 m"),
        ])  # fmt: skip
        shader = QgsRasterShader()
        shader.setRasterShaderFunction(ramp)
        layer.setRenderer(QgsSingleBandPseudoColorRenderer(layer.dataProvider(), 1, shader))
        return
    cats = [
        QgsRendererCategory(
            lvl,
            QgsFillSymbol.createSimple(
                {
                    "color": "0,0,0,0",
                    "outline_color": col,
                    "outline_width": w,
                }
            ),
            f"{lvl} m tief",
        )  # fmt: skip
        for lvl, (col, w) in DEPR_STYLE.items()
    ]
    layer.setRenderer(QgsCategorizedSymbolRenderer("level_m", cats))


def setup_type_dropdowns(project: QgsProject) -> None:
    """Every field of the point/polygon/opening layers as a checkbox or dropdown.

    Only id (auto) and notes stay free text; fields not filled while mapping
    are hidden."""
    norm = lambda p: str(p).replace("\\", "/").lower()  # noqa: E731
    points = (norm(POINTS), norm(FIRST / "sinkhole_points.gpkg"))
    sources = points + tuple(norm(p) for p in (POLYGONS, OPENINGS, FIRST / "sinkhole_polygons.gpkg",
                                               FIRST / "sinkhole_openings.gpkg"))  # fmt: skip
    epochs = UAV_EPOCHS + DOP_EPOCHS

    def value_map(values):
        items = values.items() if isinstance(values, dict) else ((v, v) for v in values)
        return QgsEditorWidgetSetup("ValueMap", {"map": [{k: v} for k, v in items]})

    for layer in project.mapLayers().values():
        src = layer.source().replace("\\", "/").lower()
        if layer.type() != 0 or not src.startswith(sources):
            continue
        is_point = src.startswith(points)
        widgets = {
            "type": QgsEditorWidgetSetup("CheckBox", CAVE),
            "water_filled": QgsEditorWidgetSetup("CheckBox", YES_NO),
            "multi": QgsEditorWidgetSetup("CheckBox", YES_NO),
            "sub_pit": QgsEditorWidgetSetup("CheckBox", YES_NO),
            "epoch": value_map(epochs),
            "source": value_map(SOURCES),
            "confidence": value_map(CONFIDENCE_POINTS if is_point else CONFIDENCE_EXTENT),
            **{k: value_map(v) for k, v in MULTI_EPOCH.items()},
            **{k: QgsEditorWidgetSetup("Hidden", {}) for k in HIDDEN},
        }
        for field, widget in widgets.items():
            idx = layer.fields().indexOf(field)
            if idx >= 0:
                layer.setEditorWidgetSetup(idx, widget)
        for field, expr in [("type", "'no cave'"), ("water_filled", "'no'"), ("multi", "'no'"),
                            ("sub_pit", "'no'")]:  # fmt: skip
            idx = layer.fields().indexOf(field)
            if idx >= 0 and not layer.defaultValueDefinition(idx).expression():
                layer.setDefaultValueDefinition(idx, QgsDefaultValue(expr))


def group_at(root, path: str):
    """Nested group for "a/b/c", created where missing."""
    node = root
    for part in path.split("/"):
        kids = [c for c in node.children() if hasattr(c, "addGroup") and c.name() == part]
        node = kids[0] if kids else node.addGroup(part)
    return node


def arrange(project: QgsProject) -> None:
    """Move every layer into its GROUPS path, in GROUPS order; unknown ones to OTHER.

    Layers are matched by source first (Hanna renames them), then by name.
    Groups left empty afterwards are removed."""
    root = project.layerTreeRoot()
    checked = {g.name(): g.itemVisibilityChecked() for g in root.findGroups(True)}
    by_src = {}
    for node in root.findLayers():
        src = node.layer().source().replace("\\", "/").lower()
        by_src.setdefault(src, node.layer().id())
        by_src.setdefault(node.layer().name(), node.layer().id())
    order, placed = [], set()
    for path, layers in GROUPS:
        for name, src, _ in layers:
            key = str(src).replace("\\", "/").lower()
            lid = by_src.get(key) or by_src.get(name)
            if lid is None and str(src).startswith("wms:"):
                lid = next((lyr.id() for lyr in project.mapLayers().values()
                            if f"layers={str(src)[4:]}&" in lyr.source()), None)  # fmt: skip
            if lid and lid not in placed:
                order.append((path, lid))
                placed.add(lid)
    order += [(OTHER, n.layer().id()) for n in root.findLayers() if n.layer().id() not in placed]
    for path, lid in order:
        node = root.findLayer(lid)
        target = group_at(root, path)
        clone = node.clone()
        target.addChildNode(clone)
        node.parent().removeChildNode(node)

    def prune(group, prefix=""):
        for child in list(group.children()):
            if hasattr(child, "addGroup"):
                full = f"{prefix}{child.name()}"
                prune(child, full + "/")
                if not child.children():
                    group.removeChildNode(child)
                else:
                    child.setExpanded(full in EXPANDED)
                    on = checked.get(child.name(), child.name() not in OFF)
                    child.setItemVisibilityChecked(on)

    prune(root)
    # group order at every level as in GROUPS; groups never share a level with layers
    paths = [path for path, _ in GROUPS] + [OTHER]

    def order(node, prefix=""):
        names = dict.fromkeys(p[len(prefix) :].split("/")[0] for p in paths if p.startswith(prefix))
        for name in reversed(list(names)):
            grp = next(
                (g for g in node.children() if hasattr(g, "addGroup") and g.name() == name), None
            )
            if grp is None:
                continue
            if node.children().index(grp) != 0:
                clone = grp.clone()
                node.insertChildNode(0, clone)
                node.removeChildNode(grp)
                grp = clone
            order(grp, f"{prefix}{name}/")

    order(root)


def setup_multi_style(project: QgsProject) -> None:
    """Multi features (several sub-pits, outline approximate) drawn orange and dashed.

    Wraps whatever symbol the layer has into a rule-based renderer once."""
    from qgis.core import QgsRuleBasedRenderer

    polys = tuple(
        str(f).replace("\\", "/").lower() for f in (POLYGONS, FIRST / "sinkhole_polygons.gpkg")
    )
    srcs = polys + tuple(
        str(f).replace("\\", "/").lower() for f in (POINTS, FIRST / "sinkhole_points.gpkg")
    )
    for layer in project.mapLayers().values():
        src = layer.source().replace("\\", "/").lower()
        if layer.type() != 0 or not src.startswith(srcs) or layer.fields().indexOf("multi") < 0:
            continue
        if not isinstance(layer.renderer(), QgsRuleBasedRenderer):
            wrap_multi(layer, src.startswith(polys))
        root = layer.renderer().rootRule()
        if layer.fields().indexOf("sub_pit") >= 0 and "sub-pit" not in [
            r.label() for r in root.children()
        ]:  # sibling of ELSE, so ELSE no longer draws sub-pits
            sym = QgsFillSymbol.createSimple(SUB_PIT)
            rule = QgsRuleBasedRenderer.Rule(sym, 0, 0, "\"sub_pit\" = 'yes'", "sub-pit")
            root.insertChild(0, rule)


def wrap_multi(layer: QgsVectorLayer, poly: bool) -> None:
    """Single symbol -> rules: multi orange (dashed for rims), everything else as before."""
    from qgis.core import QgsRuleBasedRenderer

    base = layer.renderer().symbol().clone()
    multi = base.clone()
    multi.setColor(QColor(255, 140, 0))
    if poly:
        multi.symbolLayer(0).setStrokeColor(QColor(255, 140, 0))
        multi.symbolLayer(0).setStrokeStyle(Qt.DashLine)
        multi.symbolLayer(0).setFillColor(QColor(0, 0, 0, 0))
    rule = QgsRuleBasedRenderer.Rule(None)
    rule.appendChild(QgsRuleBasedRenderer.Rule(multi, 0, 0, "\"multi\" = 'yes'", "multi"))
    rule.appendChild(QgsRuleBasedRenderer.Rule(base, 0, 0, "ELSE", "einzeln"))
    layer.setRenderer(QgsRuleBasedRenderer(rule))


def relocate(project: QgsProject) -> None:
    """Point layers whose file moved at their new source (style, name and group are
    kept); drop layers of sources that no longer exist (GONE)."""

    def norm(src: str) -> str:
        return src.replace("\\", "/").lower()

    moves = {norm(k): v for k, v in RELOCATE.items()}
    for layer in list(project.mapLayers().values()):
        src = norm(layer.source())
        if any(g in src for g in GONE):
            project.removeMapLayer(layer.id())
            print(f"  removed {src}")
        elif src in moves:
            layer.setDataSource(moves[src], layer.name(), layer.providerType())
            print(f"  moved {layer.name()} -> {moves[src]}")
            if FIRST.as_posix().lower() in norm(moves[src]):
                setup_first(layer)
    names = {norm(first_src(*spec)): name for name, spec in FIRST_LAYERS.items()}
    for layer in project.mapLayers().values():  # archive layers keep a recognisable name
        if norm(layer.source()) in names:
            layer.setName(names[norm(layer.source())])


def main(add: list[str]) -> None:
    """add: names (or name prefixes) of GROUPS layers to add if missing; "all" adds
    every missing one. Default: add nothing, so layers Hanna removed stay removed."""
    project = QgsProject.instance()
    if OUT.exists():
        project.read(str(OUT))
    else:
        project.setCrs(QgsCoordinateReferenceSystem("EPSG:32632"))
    ensure_point_layer()
    ensure_openings_layer()
    relocate(project)

    # skip layers already in the project by name *or* source (Hanna renames layers)
    def norm(src: str) -> str:
        return src.replace("\\", "/").lower()

    layers_now = project.mapLayers().values()
    existing = {layer.name() for layer in layers_now} | {norm(lyr.source()) for lyr in layers_now}
    root = project.layerTreeRoot()
    for _, layers in GROUPS:
        for name, path, visible in layers:
            path = str(path)
            if name in existing or norm(path) in existing:
                continue
            if not OUT.exists() or "all" in add:
                pass
            elif not any(name.startswith(a) for a in add):
                continue
            vector = path.endswith((".gpkg", ".shp")) or "|layername=" in path
            if path.startswith("wms:"):
                wms = path[4:]
                uri = (f"crs=EPSG:25832&dpiMode=7&format=image/png&layers={wms}"
                       f"&styles=&url={DGK25}")  # fmt: skip
                layer = QgsRasterLayer(uri, name, "wms")
                if layer.isValid():
                    layer.renderer().setOpacity(WMS_OPACITY.get(wms, 1.0))
            elif vector:
                layer = QgsVectorLayer(path, name, "ogr")
            else:
                layer = QgsRasterLayer(path, name)
            if not layer.isValid():
                print(f"  skipped (not found / invalid): {name} -> {path}")
                continue
            if name in OUTLINES:
                layer.renderer().setSymbol(QgsFillSymbol.createSimple({
                    "color": "0,0,0,0", "outline_color": OUTLINES[name], "outline_width": "0.6",
                }))  # fmt: skip
            if name in REVIEW_POINTS:
                layer.renderer().setSymbol(QgsMarkerSymbol.createSimple({
                    "name": "diamond", "color": "0,0,0,0", "outline_color": REVIEW_POINTS[name],
                    "outline_width": "0.6", "size": "4",
                }))  # fmt: skip
            if name == PHOTO_LAYER:
                setup_photos(layer)
            if name.startswith("Oeffnungen"):
                setup_openings(layer)
            if name.startswith("Neigung"):
                setup_slope(layer)
            if name == POINT_LAYER:
                setup_points(layer)
            if name.startswith("Senken"):
                setup_depressions(layer)
            if name == UNITS_LAYER:
                setup_units(layer)
            if name == FAULTS_LAYER:
                setup_faults(layer)
            if name.startswith("Referenzkontur"):
                setup_reference(layer)
            if name == GRID_LAYER:
                setup_grid(layer)
            if name == TRACING_LAYER:
                setup_tracings(layer)
            if name == SAMPLE_LAYER:
                setup_sample(layer)
            if name == CAND_LAYER:
                setup_candidates(layer)
            if name in FIRST_LAYERS:
                setup_first(layer)
            if name == ROUND_LAYER:
                setup_rounds(layer)
            if name.startswith("Schnee "):
                layer.renderer().setSymbol(QgsFillSymbol.createSimple({
                    "color": "0,200,255,90", "outline_color": "0,120,255",
                    "outline_width": "0.2"}))  # fmt: skip
            if name.startswith("Aenderungsklassen"):
                setup_change_classes(layer)
            if name.startswith("Lokales Relief"):
                setup_lrm(layer)
            project.addMapLayer(layer, False)
            root.addLayer(layer).setItemVisibilityChecked(visible)
            print(f"  added {name}")
    arrange(project)
    for name in DROPPED_LAYERS:
        for layer in project.mapLayersByName(name):
            project.removeMapLayer(layer.id())
            print(f"  removed {name}")
    setup_type_dropdowns(project)
    setup_defaults(project)
    setup_multi_style(project)
    OUT.parent.mkdir(parents=True, exist_ok=True)
    project.write(str(OUT))
    print(f"wrote {OUT}")


if __name__ == "__main__":
    qgs = QgsApplication([], False)
    qgs.initQgis()
    main(sys.argv[1:])
    qgs.exitQgis()
