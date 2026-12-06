"""Build the QGIS mapping project with every co-registered layer, ready to digitise.

Runs in QGIS's own Python, not the uv environment:

    "C:\\Program Files\\QGIS 3.44.8\\bin\\python-qgis-ltr.bat" scripts\\build_mapping_project.py

Paths follow master_thesis.paths (sibling Master_Thesis repo, or THESIS_ROOT),
but without importing the package, which isn't installed in QGIS's Python.
Everything is EPSG:32632 on the common 20 cm grid, i.e. already aligned to the
20250820 reference, so layers can be toggled against each other directly.
Writes Master_Thesis/qgis/projects/kartierung.qgz (relative paths). If the
project already exists it is only extended: layers whose name is not in it yet
are added, everything else (styles, extent, own layers) stays as saved.
The older Zugspitze.qgz is left alone.
The doline point layer (same fields as the polygon layer, auto-numbered id)
and the opening layer (small polygons of the visible dark opening/core of a
doline, mappable in every epoch incl. DOP20 and 2026, see mapping protocol)
are created on first run if they don't exist yet. New groups and layers are
inserted at their place in GROUPS, so vectors stay above the rasters.
"""

import os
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
    QgsFields,
    QgsFillSymbol,
    QgsMarkerSymbol,
    QgsPalLayerSettings,
    QgsProject,
    QgsRasterLayer,
    QgsRasterShader,
    QgsRendererCategory,
    QgsSingleBandPseudoColorRenderer,
    QgsVectorFileWriter,
    QgsVectorLayer,
    QgsVectorLayerSimpleLabeling,
    QgsWkbTypes,
)
from qgis.PyQt.QtCore import QMetaType
from qgis.PyQt.QtGui import QColor

ROOT = Path(os.environ.get("THESIS_ROOT", Path(__file__).resolve().parents[2] / "Master_Thesis"))
CO = ROOT / "data" / "interim" / "coregistered_20cm"
OUT = ROOT / "qgis" / "projects" / "kartierung.qgz"
FOOTPRINTS = ROOT / "data" / "processed" / "uav_footprints.gpkg"
PHOTOS = ROOT / "fieldwork" / "field_data" / "field_photos.gpkg"
POLYGONS = ROOT / "data" / "manual" / "sinkhole_polygons.gpkg"
POINTS = ROOT / "data" / "manual" / "sinkhole_points.gpkg"
POINT_LAYER = "Dolinen-Punkte (zu setzen)"
OPENINGS = ROOT / "data" / "manual" / "sinkhole_openings.gpkg"
OPENING_LAYER = "Oeffnungen (alle Epochen)"
REF_RIMS = ROOT / "data" / "processed" / "reference_rims_lidar.gpkg"  # make_reference_rims.py
GRID = ROOT / "data" / "manual" / "mapping_grid.gpkg"  # scripts/make_mapping_grid.py
GRID_LAYER = "Suchraster 100 m (done abhaken)"
DROPPED_LAYERS = ["DOP 2003-09-04"]  # epoch dropped 2026-12-06
LIDAR_SOURCE = "UAV RGB + LiDAR hillshade"
EPOCH_SOURCE = {"2026-08-27": "UAV RGB (Mavic 3M)"}  # rim source per epoch, else LIDAR_SOURCE
UAV_EPOCHS = ["2024-10-25", "2025-06-04", "2025-08-20", "2026-08-27"]
DOP_EPOCHS = ["2006-07-02", "2009-09-01", "2012-07-27", "2015-07-01",
              "2018-09-11", "2020-07-08", "2022-06-12", "2024-07-30"]  # fmt: skip
DEPR = ROOT / "data" / "processed" / "depressions"
REVIEW = ROOT / "data" / "processed" / "mapping_review.gpkg"
GLACIAL = ROOT / "data" / "processed" / "glacial"
DGK_VEC = ROOT / "data" / "raw" / "dgk25" / "dgk25_vector.gpkg"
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
SOURCES = ["UAV RGB + LiDAR hillshade", "UAV RGB (Mavic 3M)", "UAV RGB", "DOP20", "field"]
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
# one filtered, editable layer per epoch of the same polygon file
EPOCH_LAYERS = {"Okt 2024": "2024-10-25", "Jun 2025": "2025-06-04",
                "Aug 2025 (Referenz)": "2025-08-20", "Aug 2026": "2026-08-27"}  # fmt: skip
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
    "Umriss groesste Befliegung (Aug 2026 3M)": "0,0,0",
    "Umrisse aller Fluege": "120,120,120",
    "Dolinen-Polygone (zu digitalisieren)": "230,30,30",
    "Tiefe Senken ohne Punkt (> 1 m)": "255,0,255",
    **{f"Polygone {label}": "230,30,30" for label in EPOCH_LAYERS},
    "Gletscher Kleine Eiszeit (max., Rekonstruktion)": "0,90,200",
    "Gletscher 1892": "0,170,255",
    "Gletscher 1949-2025": "150,210,255",
}
# review points: name -> marker colour
REVIEW_POINTS = {
    "Punkte ohne Senke (> 5 m)": "255,140,0",
    "Alte Punkte ohne Treffer (> 10 m)": "0,200,0",
}

# (group, [(layer name, path, visible)]), top of the legend first
GROUPS = [
    ("Kartierung", [
        (GRID_LAYER, f"{GRID}|layername=grid", True),
        (POINT_LAYER, f"{POINTS}|layername=sinkhole_points", True),
        ("Dolinen-Polygone (zu digitalisieren)", f"{POLYGONS}|layername=sinkholes", True),
        (OPENING_LAYER, f"{OPENINGS}|layername=openings", True),
        ("Feldpunkte Aug 2026",
         str(ROOT / "fieldwork/field_data/fieldwork_annotations.gpkg"), True),
        (PHOTO_LAYER, f"{PHOTOS}|layername=field_photos", True),
        ("Dolinenpunkte (Sinkholes.shp)", str(ROOT / "data/manual/Sinkholes.shp"), True),
        ("Verdachtsflaechen", str(ROOT / "data/manual/Suspicious_Areas.shp"), False),
        ("Umriss groesste Befliegung (Aug 2026 3M)", f"{FOOTPRINTS}|layername=largest", True),
        ("Umrisse aller Fluege", f"{FOOTPRINTS}|layername=footprints", False),
    ]),
    # review layers (make_mapping_review.py) are one-off: drag them in when needed
    ("Polygone pro Epoche", [
        (f"Polygone {label}", f"{POLYGONS}|layername=sinkholes|subset=\"epoch\" = '{ep}'",
         ep == "2025-08-20")
        for label, ep in EPOCH_LAYERS.items()
    ]),
    ("Senken aus LiDAR-DSM", [
        *[(f"Referenzkontur LiDAR {lab} (pro Punkt)", f"{REF_RIMS}|layername={ep}",
           ep == "20250820")
          for lab, ep in [("Aug 2025", "20250820"), ("Okt 2024", "20241025"),
                          ("Jun 2025 (Schnee!)", "20250604")]],
        ("Senkenkonturen Aug 2025", f"{DEPR / 'depressions.gpkg'}|layername=20250820", True),
        ("Senkenkonturen Okt 2024", f"{DEPR / 'depressions.gpkg'}|layername=20241025", False),
        ("Senkenkonturen Jun 2025 (Schnee!)",
         f"{DEPR / 'depressions.gpkg'}|layername=20250604", False),
        ("Senkentiefe Aug 2025 [m]", DEPR / "20250820_depth.tif", False),
    ]),
    ("Form ohne Lichtrichtung (LiDAR)", [
        *[(f"Schummerung multidirektional {lab}",
           CO / f"hillshade/{ep}_terra_ppk_lidar_dsm_hillshade_multi.tif", False)
          for lab, ep in [("Aug 2025", "20250820"), ("Jun 2025", "20250604"),
                          ("Okt 2024", "20241025")]],
        *[(f"Neigung {lab} [Grad]", CO / f"hillshade/{ep}_terra_ppk_lidar_dsm_slope.tif", False)
          for lab, ep in [("Aug 2025", "20250820"), ("Jun 2025", "20250604"),
                          ("Okt 2024", "20241025")]],
    ]),
    ("Gletscherstaende", [
        ("Gletscher Kleine Eiszeit (max., Rekonstruktion)",
         f"{GLACIAL / 'glacier_outlines.gpkg'}|layername=outlines|subset=\"year\" = 1850", True),
        ("Gletscher 1892", f"{GLACIAL / 'glacier_outlines.gpkg'}|layername=outlines"
         "|subset=\"year\" = 1892", True),
        ("Gletscher 1949-2025", f"{GLACIAL / 'glacier_outlines.gpkg'}|layername=outlines"
         "|subset=\"year\" >= 1949", False),
    ]),
    ("Glazialmorphologie (DGM1)", [
        ("Lokales Relief DGM1 (Waelle rot, Senken blau)", GLACIAL / "lrm.tif", False),
        ("Schummerung DGM1 multidirektional (gross)", GLACIAL / "hillshade_multi.tif", False),
    ]),
    ("Geologie dGK25 (LfU Bayern, CC BY 4.0)", [
        (FAULTS_LAYER, f"{DGK_VEC}|layername=faults", True),
        (UNITS_LAYER, f"{DGK_VEC}|layername=units", False),
        ("Stoerungen / Strukturlinien (dGK25)", "wms:strukturln_dgk25", True),
        ("Geologische Einheiten (dGK25)", "wms:geoleinheit_dgk25", False),
        ("GK25 gescannt mit Kuerzeln", "wms:dgk25_raster", False),
    ]),
    ("Schummerung (LiDAR)", [
        ("Aug 2025 LiDAR", CO / "hillshade/20250820_terra_ppk_lidar_dsm_hillshade.tif", True),
        ("Jun 2025 LiDAR", CO / "hillshade/20250604_terra_ppk_lidar_dsm_hillshade.tif", False),
        ("Okt 2024 LiDAR", CO / "hillshade/20241025_terra_ppk_lidar_dsm_hillshade.tif", False),
        ("DGM1", CO / "hillshade/bavaria_dgm1_hillshade.tif", False),
    ]),
    ("Drohnen-Orthos", [
        ("Aug 2025 RGB (Referenz)", CO / "20250820_terra_ppk_rgb_om.tif", True),
        ("Aug 2026 RGB (3M)",
         CO / "20260827_terra_rtk_rgb_om_20cm_local_coregistration.tif", False),
        ("Aug 2026 Thermal (3T)",
         CO / "20260827_terra_rtk_thermal_ir_om_20cm_local_coregistration.tif", False),
        ("Jun 2025 RGB (Schnee!)", CO / "20250604_terra_ppk_rgb_om.tif", False),
        ("Okt 2024 RGB", CO / "20241025_terra_ppk_rgb_om.tif", False),
    ]),
    ("Historische DOP20", [
        (f"DOP {d}", CO / f"bavaria_dop20_{d}.tif", False)
        for d in ["2024-07-30", "2022-06-12", "2020-07-08", "2018-09-11", "2015-07-01",
                  "2012-07-27", "2009-09-01", "2006-07-02"]
    ]),
    ("Hilfslayer", [
        ("LoD95 Jun -> Aug 2025 [m]",
         ROOT / "data/processed/uncertainty_1m/lod95_20250820_20250604.tif", False),
        ("LoD95 Okt 2024 -> Aug 2025 [m]",
         ROOT / "data/processed/uncertainty_1m/lod95_20250820_20241025.tif", False),
    ]),
]  # fmt: skip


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
                values["id"] = near_id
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
    sources = tuple(str(f).replace("\\", "/").lower() for f in (POINTS, POLYGONS, OPENINGS))
    epochs = UAV_EPOCHS + DOP_EPOCHS

    def value_map(values):
        items = values.items() if isinstance(values, dict) else ((v, v) for v in values)
        return QgsEditorWidgetSetup("ValueMap", {"map": [{k: v} for k, v in items]})

    for layer in project.mapLayers().values():
        src = layer.source().replace("\\", "/").lower()
        if layer.type() != 0 or not src.startswith(sources):
            continue
        is_point = src.startswith(sources[0])
        widgets = {
            "type": QgsEditorWidgetSetup("CheckBox", CAVE),
            "water_filled": QgsEditorWidgetSetup("CheckBox", YES_NO),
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
        for field, expr in [("type", "'no cave'"), ("water_filled", "'no'")]:
            idx = layer.fields().indexOf(field)
            if idx >= 0 and not layer.defaultValueDefinition(idx).expression():
                layer.setDefaultValueDefinition(idx, QgsDefaultValue(expr))


def main() -> None:
    project = QgsProject.instance()
    if OUT.exists():
        project.read(str(OUT))
    else:
        project.setCrs(QgsCoordinateReferenceSystem("EPSG:32632"))
    ensure_point_layer()
    ensure_openings_layer()

    # skip layers already in the project by name *or* source (Hanna renames layers)
    def norm(src: str) -> str:
        return src.replace("\\", "/").lower()

    layers_now = project.mapLayers().values()
    existing = {layer.name() for layer in layers_now} | {norm(lyr.source()) for lyr in layers_now}
    root = project.layerTreeRoot()
    for g_idx, (group_name, layers) in enumerate(GROUPS):
        group = root.findGroup(group_name) or root.insertGroup(g_idx, group_name)
        for l_idx, (name, path, visible) in enumerate(layers):
            path = str(path)
            if name in existing or norm(path) in existing:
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
            if name == OPENING_LAYER:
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
            if name.startswith("Lokales Relief"):
                setup_lrm(layer)
            project.addMapLayer(layer, False)
            pos = min(l_idx, len(group.children()))
            group.insertLayer(pos, layer).setItemVisibilityChecked(visible)
            print(f"  added {name}")
        if group_name not in (
            "Kartierung",
            "Schummerung (LiDAR)",
            "Senken aus LiDAR-DSM",
            "Polygone pro Epoche",
        ):
            group.setExpanded(False)
    for name in DROPPED_LAYERS:
        for layer in project.mapLayersByName(name):
            project.removeMapLayer(layer.id())
            print(f"  removed {name}")
    setup_type_dropdowns(project)
    setup_defaults(project)
    OUT.parent.mkdir(parents=True, exist_ok=True)
    project.write(str(OUT))
    print(f"wrote {OUT}")


if __name__ == "__main__":
    qgs = QgsApplication([], False)
    qgs.initQgis()
    main()
    qgs.exitQgis()
