from pathlib import Path

from software.ml.training.prepare_neu_det import parse_voc_xml, voc_box_to_yolo


def test_voc_box_to_yolo_normalizes_coordinates():
    xc, yc, w, h = voc_box_to_yolo(20, 40, 100, 120, 200, 200)
    assert (xc, yc, w, h) == (0.3, 0.4, 0.4, 0.4)


def test_parse_voc_xml_extracts_yolo_lines(tmp_path: Path):
    xml = tmp_path / "crazing_1.xml"
    xml.write_text(
        """<annotation>
  <size><width>200</width><height>200</height><depth>1</depth></size>
  <object>
    <name>crazing</name>
    <bndbox><xmin>0</xmin><ymin>0</ymin><xmax>100</xmax><ymax>100</ymax></bndbox>
  </object>
  <object>
    <name>scratches</name>
    <bndbox><xmin>100</xmin><ymin>100</ymin><xmax>200</xmax><ymax>200</ymax></bndbox>
  </object>
</annotation>""",
        encoding="utf-8",
    )
    lines = parse_voc_xml(xml)
    assert lines == [
        "0 0.250000 0.250000 0.500000 0.500000",
        "5 0.750000 0.750000 0.500000 0.500000",
    ]
