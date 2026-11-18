import marimo

__generated_with = "0.25.2"
app = marimo.App(width="medium", app_title="02 · File structure and tags")


@app.cell
def _():
    import marimo as mo
    import pydicom
    from pathlib import Path

    DATA = (mo.notebook_dir() / ".." / "data").resolve()
    CT_FILE = sorted((DATA / "chest_petct").glob("ct-*.dcm"))[60]
    return CT_FILE, DATA, mo, pydicom


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    # Block 2 - Inside a DICOM file

    ## 2.1 Inspect the bytes

    A Part 10 file begins with a 128-byte preamble, the four-byte `DICM` prefix and File Meta Information. The dataset follows. Move the slider to find the prefix in the ASCII view.

    Offsets in a hex viewer are often hexadecimal. The prefix starts at byte 128 in decimal, shown as `0x80` in hex. The ASCII view helps you recognise text while the hex columns show the exact encoded bytes.

    > **Predict.** What byte offset follows the prefix?
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    offset = mo.ui.slider(0, 512, step=16, value=112, label="offset (bytes)", show_value=True)
    offset
    return (offset,)


@app.cell
def _(CT_FILE, mo, offset):
    def hexdump(buf: bytes, start: int, n: int = 128) -> str:
        lines = []
        for i in range(start, min(start + n, len(buf)), 16):
            chunk = buf[i : i + 16]
            hx = " ".join(f"{b:02x}" for b in chunk)
            asc = "".join(chr(b) if 32 <= b < 127 else "·" for b in chunk)
            lines.append(f"{i:08x}  {hx:<48}  {asc}")
        return "\n".join(lines)

    raw_bytes = CT_FILE.read_bytes()
    mo.md(f"```\n{hexdump(raw_bytes, offset.value)}\n```")
    return (raw_bytes,)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 2.2 Read a data element

    A tag identifies an element by group and element number. Value representation (VR) tells you how to interpret its value and value length gives the encoded byte count. Value multiplicity counts values. File Meta Information uses group `0002` and Explicit VR Little Endian.

    For a decimal string, the characters in the number, separators and any padding all affect the byte length. A single value such as `0.625` therefore occupies more than one byte even though its multiplicity is one.

    > **Think it through.** If a field holds three decimal strings, can you infer its byte count from its multiplicity?
    """)
    return


@app.cell
def _(raw_bytes):
    import struct

    LONG_VRS = {b"OB", b"OD", b"OF", b"OL", b"OV", b"OW", b"SQ", b"SV", b"UC", b"UN", b"UR", b"UT", b"UV"}

    def read_file_meta(buf: bytes):
        assert buf[128:132] == b"DICM", "Expected a DICOM Part 10 file."
        pos = 132
        result = []
        while True:
            group, elem = struct.unpack_from("<HH", buf, pos)
            if group != 0x0002:  # end of File Meta
                break
            vr = buf[pos + 4 : pos + 6]
            if vr in LONG_VRS:
                (dl,) = struct.unpack_from("<I", buf, pos + 8)
                start = pos + 12
            else:
                (dl,) = struct.unpack_from("<H", buf, pos + 6)
                start = pos + 8
            value = buf[start : start + dl]
            if vr in (b"UI", b"SH", b"AE", b"CS", b"LO"):
                value = value.rstrip(b"\x00 ").decode()
            elif vr == b"UL":
                value = struct.unpack("<I", value)[0]
            else:
                value = value.hex(" ")
            result.append({"tag": f"({group:04X},{elem:04X})", "VR": vr.decode(), "length": dl, "value": value})
            pos = start + dl
        return result, pos

    parsed_meta, meta_end = read_file_meta(raw_bytes)
    parsed_meta
    return (meta_end,)


@app.cell
def _(CT_FILE, meta_end, mo, pydicom):
    ds_ct = pydicom.dcmread(CT_FILE)
    mo.vstack(
        [
            mo.md(f"The dataset begins at byte **{meta_end}**. Compare the File Meta fields parsed by pydicom."),
            ds_ct.file_meta,
        ]
    )
    return (ds_ct,)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 2.3 Transfer syntax

    Compare the syntax names and UIDs. Explicit VR carries the VR in the byte stream, while Implicit VR generally requires a tag lookup. The syntax also determines byte order and can specify compressed pixel data.

    Separate encoding checks from image checks. Compare transfer syntax when diagnosing why a decoder fails, then compare decoded shape and data type when diagnosing unexpected output.

    > **Predict.** Can equal-sized CT images require different decoders? Which field tells you?
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 2.4 Access attributes with pydicom

    Access one field by keyword and by numeric tag. Compare the returned types. Use the DataElement when you also need its `.VR`.
    """)
    return


@app.cell
def _(ds_ct):
    from pydicom.tag import Tag
    from pydicom.datadict import keyword_for_tag, tag_for_keyword, dictionary_VR, dictionary_description

    examples = {
        "ds_ct.PatientID  (keyword)": ds_ct.PatientID,
        "ds_ct[0x0010, 0x0020].value  (tag)": ds_ct[0x0010, 0x0020].value,
        "ds_ct['PatientID'].VR": ds_ct["PatientID"].VR,
        "ds_ct.get('ContrastBolusAgent', 'missing')": ds_ct.get("ContrastBolusAgent", "missing"),
        "'PixelSpacing' in ds_ct": "PixelSpacing" in ds_ct,
        "ds_ct.PixelSpacing  (VM=2)": list(ds_ct.PixelSpacing),
        "type(ds_ct.SliceThickness)  (DS)": type(ds_ct.SliceThickness).__name__,
        "keyword_for_tag(0x00180050)": keyword_for_tag(0x00180050),
        "tag_for_keyword('KVP')": str(Tag(tag_for_keyword("KVP"))),
        "dictionary_VR('StudyDate')": dictionary_VR("StudyDate"),
        "dictionary_description(0x00280030)": dictionary_description(0x00280030),
    }
    examples
    return


@app.cell(hide_code=True)
def _(mo):
    mo.callout(
        mo.md(r"""
    Dot notation raises `AttributeError` for an absent keyword. Try `ds.get("BodyPartExamined")` for optional data.
    """),
        kind="warn",
    )
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 2.5 Explore value representations

    Find examples of `PN` (person name), `UI` (UID), `DS` (decimal string), `CS` (code string) and `SQ` (sequence). Explain what the suffix of a value like `065Y` adds to the number.

    Keep `UI` and age strings as text when building a table. Convert `DS` fields such as pixel spacing only when you need numerical operations, and handle a multi-value field element by element.
    """)
    return


@app.cell(hide_code=True)
def _(DATA, mo):
    _files = {
        "Chest CT (GE, JPEG-LS)": str(sorted((DATA / "chest_petct").glob("ct-*.dcm"))[60]),
        "PET (GE)": str(sorted((DATA / "chest_petct").glob("pt-nac-1-*.dcm"))[60]),
        "SEG (segmentation)": str(DATA / "chest_petct" / "subject_hierarchy_export.SEG2022-08-16_163840.dcm"),
        "CR - limb radiograph (MONOCHROME1)": str(DATA / "single" / "CR_monochrome1.dcm"),
        "MR with overlay (Siemens)": str(DATA / "single" / "mr_with_overlay.dcm"),
        "Colour ultrasound": str(DATA / "single" / "US_rgb.dcm"),
    }
    file_picker = mo.ui.dropdown(_files, value="Chest CT (GE, JPEG-LS)", label="file")
    search_tags = mo.ui.text(placeholder="e.g. Patient, 0018, Spacing, Kernel", label="Search tags")
    mo.hstack([file_picker, search_tags], justify="start")
    return search_tags, file_picker


@app.cell
def _(mo, pydicom, search_tags, file_picker):
    def tag_table(ds, query=""):
        rows = []
        for el in ds.iterall():  # iterall includes elements inside sequences.
            if el.tag == 0x7FE00010:
                sample_value = f"<{len(el.value)} pixel bytes>"
            elif el.VR == "SQ":
                sample_value = f"<sequence: {len(el.value)} items>"
            elif el.VR in ("OB", "OW", "UN", "OF", "OD"):
                sample_value = f"<{len(el.value) if el.value else 0} bytes>"
            else:
                sample_value = str(el.value)[:80]
            row = {
                "tag": str(el.tag),
                "display_name": el.name,
                "keyword": el.keyword,
                "VR": el.VR,
                "VM": el.VM,
                "private": "🔒" if el.tag.is_private else "",
                "value": sample_value,
            }
            if query.lower() in " ".join(map(str, row.values())).lower():
                rows.append(row)
        return rows

    _ds = pydicom.dcmread(file_picker.value, stop_before_pixels=False)
    _w = tag_table(_ds, search_tags.value)
    mo.vstack(
        [
            mo.md(f"**{len(_w)}** matching elements"),
            mo.ui.table(_w, selection=None, page_size=15, show_column_summaries=False),
        ]
    )
    return (tag_table,)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 2.6 Sequences

    An `SQ` holds a list of datasets. Expand the example and find a field inside an item.

    The meaning of a nested value depends on its parent sequence. For example, a referenced SOP Instance UID identifies the source image when it appears under a source image reference. Include the path through the sequence when reporting where you found it.

    > **Predict.** Will a loop over the outer dataset reach that field?
    """)
    return


@app.cell
def _(DATA, pydicom):
    ds_seg = pydicom.dcmread(DATA / "chest_petct" / "subject_hierarchy_export.SEG2022-08-16_163840.dcm")

    segment_info = [
        {
            "SegmentNumber": s.SegmentNumber,
            "SegmentLabel": s.SegmentLabel,
            "category (SNOMED code)": f"{s.SegmentedPropertyCategoryCodeSequence[0].CodeMeaning} "
            f"({s.SegmentedPropertyCategoryCodeSequence[0].CodeValue})",
            "algorithm": s.SegmentAlgorithmType,
        }
        for s in ds_seg.SegmentSequence
    ]
    segment_info
    return (ds_seg,)


@app.cell
def _(ds_seg):
    # Follow the nested sequence items to the referenced attribute.
    ds_seg.ReferencedSeriesSequence[0].ReferencedInstanceSequence[0].ReferencedSOPInstanceUID
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 2.7 Private tags

    Inspect a private element and its private creator. The creator identifies the vendor namespace. Private fields can carry acquisition details or identifying information, so include them in a dataset audit.
    """)
    return


@app.cell
def _(ds_ct):
    private_creators = {
        f"{el.tag.group:04X}": el.value
        for el in ds_ct
        if el.tag.is_private and el.tag.element == 0x0010
    }
    private_count = sum(1 for el in ds_ct if el.tag.is_private)
    {"private element count": private_count, "Private Creators": private_creators}
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 2.8 Modify and save

    Identify the field changed in the example. Reopen the saved copy and confirm the new value survives the round trip.

    > **Think it through.** Which other fields would you compare with the original?
    """)
    return


@app.cell
def _(CT_FILE, pydicom):
    from io import BytesIO

    _d = pydicom.dcmread(CT_FILE)
    _d.PatientName = "Student^Test"
    _d.SeriesDescription = "Edited in the lab"
    _d.add_new(0x00204000, "LT", "Comment added with pydicom")  # add ImageComments
    del _d.ReferencedImageSequence

    _buf = BytesIO()
    _d.save_as(_buf, enforce_file_format=True)
    _buf.seek(0)
    _r = pydicom.dcmread(_buf)
    {
        "PatientName": str(_r.PatientName),
        "SeriesDescription": _r.SeriesDescription,
        "ImageComments": _r.ImageComments,
        "ReferencedImageSequence present?": "ReferencedImageSequence" in _r,
        "file size [bytes]": _buf.getbuffer().nbytes,
    }
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Exercise 2.1 - Build an acquisition summary

    Read each field in `acquisition_summary` from `ds_ct`. Convert `KVP` and `SliceThickness` to floats, preserve the unit in `PatientAge`, and handle missing `BodyPartExamined`. Compare which fields describe the scanner and which describe the acquisition.
    """)
    return


@app.cell
def _(ds_ct):
    acquisition_summary = {
        "Manufacturer": None,  # TODO e.g. ds_ct.Manufacturer
        "ManufacturerModelName": None,  # TODO
        "KVP": None,  # TODO tube voltage in kV as float
        "SliceThickness": None,  # TODO spacing in mm as float
        "ConvolutionKernel": None,  # TODO reconstruction kernel
        "PatientAge": None,  # TODO
        "BodyPartExamined": None,  # TODO use .get for this optional attribute
    }
    return (acquisition_summary,)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Exercise 2.2 - Inventory a mixed folder

    Read each `.dcm` header under `data/chest_petct/` with `stop_before_pixels=True`. Fill `series_counts` with counts by series description for this folder. Reconcile the sum with the file count.

    > **Think it through.** What happens when descriptions repeat? As an extension, group by `SeriesInstanceUID` and keep the description as a display label.
    """)
    return


@app.cell
def _(DATA, pydicom):
    series_counts = {}
    # TODO: read each DICOM header in the chest_petct folder.
    #       Count files by SeriesDescription.
    series_counts
    return (series_counts,)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Exercise 2.3 - Find nested elements

    Implement `find_keywords(ds, vr)` to return matching keywords, including repeats inside sequences. Compare recursive and top-level counts for `CS`, `SQ` and `UI` in the SEG dataset and show one nested field.
    """)
    return


@app.cell
def _():
    def find_keywords(ds, vr):
        # TODO
        return []
    return (find_keywords,)


@app.cell(hide_code=True)
def _(mo):
    mo.callout(
        mo.md(r"""
    **Before moving on.** Which metadata fields would you inspect before decoding the pixel bytes into an array?
    """),
        kind="info",
    )
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Review questions

    1. What information can you obtain from File Meta before decoding the dataset?
    2. Why can multiplicity and value length differ for a decimal string?
    3. How could you demonstrate that your inventory handles two series with the same description?
    """)
    return


if __name__ == "__main__":
    app.run()
