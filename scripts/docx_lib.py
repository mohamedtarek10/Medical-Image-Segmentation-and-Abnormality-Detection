"""Minimal .docx writer (standard library only): headings, text, lists, tables, figures, native Word equations."""
import re, struct, zipfile
from pathlib import Path
from xml.sax.saxutils import escape as esc

NS = ('xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main" xmlns:r="http://schemas.openxmlformats.org/officeDocument/2006/relationships" '
      'xmlns:m="http://schemas.openxmlformats.org/officeDocument/2006/math" xmlns:wp="http://schemas.openxmlformats.org/drawingml/2006/wordprocessingDrawing" '
      'xmlns:a="http://schemas.openxmlformats.org/drawingml/2006/main" xmlns:pic="http://schemas.openxmlformats.org/drawingml/2006/picture"')
PLAIN = '<m:rPr><m:sty m:val="p"/></m:rPr>'
NOSUP = '<m:supHide m:val="1"/>'
SHADE = '<w:shd w:val="clear" w:color="auto" w:fill="E8F0FA"/>'
RIGHT = '<w:jc w:val="right"/>'
TEXT_W = 9026   # A4 with 1 inch margins, in twentieths of a point


# ---- equations (OMML) ----
def t(s, plain=False): return f'<m:r>{PLAIN if plain else ""}<w:rPr><w:rFonts w:ascii="Cambria Math" w:hAnsi="Cambria Math"/></w:rPr><m:t xml:space="preserve">{esc(s)}</m:t></m:r>'
def _j(x): return x if x.startswith("<m:") else t(x)
def frac(a, b): return f"<m:f><m:num>{_j(a)}</m:num><m:den>{_j(b)}</m:den></m:f>"
def sub(a, b): return f"<m:sSub><m:e>{_j(a)}</m:e><m:sub>{_j(b)}</m:sub></m:sSub>"
def sup(a, b): return f"<m:sSup><m:e>{_j(a)}</m:e><m:sup>{_j(b)}</m:sup></m:sSup>"
def subsup(a, b, c): return f"<m:sSubSup><m:e>{_j(a)}</m:e><m:sub>{_j(b)}</m:sub><m:sup>{_j(c)}</m:sup></m:sSubSup>"
def summ(lo, hi, e): return f'<m:nary><m:naryPr><m:chr m:val="∑"/><m:limLoc m:val="undOvr"/>{"" if hi else NOSUP}</m:naryPr><m:sub>{_j(lo)}</m:sub><m:sup>{_j(hi) if hi else ""}</m:sup><m:e>{_j(e)}</m:e></m:nary>'
def par(e, a="(", b=")"): return f'<m:d><m:dPr><m:begChr m:val="{a}"/><m:endChr m:val="{b}"/></m:dPr><m:e>{_j(e)}</m:e></m:d>'
def fn(n, lo=None):
    b = t(n, True)
    return f"<m:limLow><m:e>{b}</m:e><m:lim>{_j(lo)}</m:lim></m:limLow>" if lo else b
def cat(*x): return "".join(_j(i) for i in x)


class Doc:
    def __init__(self):
        self.b, self.media, self.nf, self.nt, self.ne, self.lists = [], [], 0, 0, 0, 1

    def runs(self, s, base=""):
        out = []
        for p in re.split(r"(\*\*.+?\*\*|`.+?`|_\{.+?\}_)", s):
            if not p: continue
            pr = base
            if p.startswith("**"): p, pr = p[2:-2], base + "<w:b/>"
            elif p.startswith("`"): p, pr = p[1:-1], '<w:rFonts w:ascii="Consolas" w:hAnsi="Consolas" w:cs="Consolas"/>' + base + '<w:sz w:val="19"/>'
            elif p.startswith("_{"): p, pr = p[2:-2], base + "<w:i/>"
            out.append(f'<w:r>{f"<w:rPr>{pr}</w:rPr>" if pr else ""}<w:t xml:space="preserve">{esc(p)}</w:t></w:r>')
        return "".join(out)

    def p(self, s, style=None, ppr=""):
        st = f'<w:pStyle w:val="{style}"/>' if style else ""
        self.b.append(f'<w:p>{f"<w:pPr>{st}{ppr}</w:pPr>" if st or ppr else ""}{self.runs(s)}</w:p>')

    def h(self, lvl, s): self.p(s, f"Heading{lvl}")
    def br(self): self.b.append('<w:p><w:r><w:br w:type="page"/></w:r></w:p>')

    def bullets(self, items, num=False):
        if num: self.lists += 1
        n = self.lists if num else 1
        for i in items: self.p(i, "ListParagraph", f'<w:numPr><w:ilvl w:val="0"/><w:numId w:val="{n}"/></w:numPr>')

    def eq(self, *x):
        """Centred equation with its number at the right margin."""
        self.ne += 1
        W = (700, TEXT_W - 1400, 700); no = '<w:tcBorders/><w:vAlign w:val="center"/>'
        cell = lambda w, body: f'<w:tc><w:tcPr><w:tcW w:w="{w}" w:type="dxa"/>{no}</w:tcPr>{body}</w:tc>'
        sp = '<w:spacing w:before="40" w:after="40"/>'
        self.b.append(f'<w:tbl><w:tblPr><w:tblW w:w="{TEXT_W}" w:type="dxa"/><w:tblLayout w:type="fixed"/></w:tblPr><w:tblGrid>' + "".join(f'<w:gridCol w:w="{w}"/>' for w in W) + '</w:tblGrid><w:tr><w:trPr><w:cantSplit/></w:trPr>'
                      + cell(W[0], f"<w:p><w:pPr>{sp}</w:pPr></w:p>") + cell(W[1], f'<w:p><w:pPr>{sp}<w:jc w:val="center"/></w:pPr><m:oMathPara><m:oMathParaPr><m:jc m:val="center"/></m:oMathParaPr><m:oMath>{cat(*x)}</m:oMath></m:oMathPara></w:p>')
                      + cell(W[2], f'<w:p><w:pPr>{sp}<w:jc w:val="right"/></w:pPr><w:r><w:t>({self.ne})</w:t></w:r></w:p>') + '</w:tr></w:tbl><w:p><w:pPr><w:spacing w:after="0" w:line="120" w:lineRule="exact"/></w:pPr></w:p>')

    def _cap(self, kind, n, s, ppr=""):
        self.b.append(f'<w:p><w:pPr><w:pStyle w:val="Caption"/>{ppr}</w:pPr><w:r><w:rPr><w:b/></w:rPr><w:t xml:space="preserve">{kind} </w:t></w:r><w:fldSimple w:instr=" SEQ {kind} \\* ARABIC "><w:r><w:rPr><w:b/></w:rPr><w:t>{n}</w:t></w:r></w:fldSimple>{self.runs(". " + s)}</w:p>')

    def fig(self, path, cap, width=6.2, alt=None):
        self.nf += 1; data = Path(path).read_bytes(); w, h = struct.unpack(">II", data[16:24]); cx = int(width * 914400); cy = int(cx * h / w); i = len(self.media) + 1
        self.media.append((f"image{i}.png", data)); a = esc(alt or cap, {'"': "&quot;"})
        self.b.append(f'<w:p><w:pPr><w:keepNext/><w:spacing w:before="160" w:after="60"/><w:jc w:val="center"/></w:pPr><w:r><w:drawing><wp:inline><wp:extent cx="{cx}" cy="{cy}"/><wp:docPr id="{i}" name="Figure {i}" descr="{a}"/><a:graphic><a:graphicData uri="http://schemas.openxmlformats.org/drawingml/2006/picture"><pic:pic><pic:nvPicPr><pic:cNvPr id="{i}" name="image{i}.png"/><pic:cNvPicPr/></pic:nvPicPr><pic:blipFill><a:blip r:embed="img{i}"/><a:stretch><a:fillRect/></a:stretch></pic:blipFill><pic:spPr><a:xfrm><a:off x="0" y="0"/><a:ext cx="{cx}" cy="{cy}"/></a:xfrm><a:prstGeom prst="rect"><a:avLst/></a:prstGeom></pic:spPr></pic:pic></a:graphicData></a:graphic></wp:inline></w:drawing></w:r></w:p>')
        self._cap("Figure", self.nf, cap)

    def table(self, cap, head, rows, widths, right=()):
        """widths: relative. right: indexes of right-aligned (numeric) columns."""
        self.nt += 1; self._cap("Table", self.nt, cap, "<w:keepNext/>"); s = sum(widths); W = [int(TEXT_W * x / s) for x in widths]; W[-1] += TEXT_W - sum(W)
        line = lambda c, z: "".join(f'<w:{e} w:val="single" w:sz="{z}" w:space="0" w:color="{c}"/>' for e in ("top", "bottom"))
        x = [f'<w:tbl><w:tblPr><w:tblW w:w="{TEXT_W}" w:type="dxa"/><w:tblBorders>{line("7F7F7F", 8)}<w:insideH w:val="single" w:sz="4" w:space="0" w:color="D9D9D9"/></w:tblBorders><w:tblLayout w:type="fixed"/><w:tblCellMar><w:top w:w="50" w:type="dxa"/><w:left w:w="90" w:type="dxa"/><w:bottom w:w="50" w:type="dxa"/><w:right w:w="90" w:type="dxa"/></w:tblCellMar></w:tblPr><w:tblGrid>' + "".join(f'<w:gridCol w:w="{w}"/>' for w in W) + "</w:tblGrid>"]
        for k, r in enumerate([head] + rows):
            assert len(r) == len(W), (cap, r)
            x.append(f'<w:tr><w:trPr><w:cantSplit/>{"<w:tblHeader/>" if k == 0 else ""}</w:trPr>' + "".join(
                f'<w:tc><w:tcPr><w:tcW w:w="{w}" w:type="dxa"/>{SHADE if k == 0 else ""}</w:tcPr><w:p><w:pPr><w:pStyle w:val="TableText"/>{"<w:keepNext/>" if k < len(rows) and len(rows) <= 14 else ""}{RIGHT if j in right else ""}</w:pPr>{self.runs(str(c), "<w:b/>" if k == 0 else "")}</w:p></w:tc>' for j, (c, w) in enumerate(zip(r, W))) + "</w:tr>")
        self.b.append("".join(x) + '</w:tbl><w:p><w:pPr><w:spacing w:after="80"/></w:pPr></w:p>')

    def code(self, lines):
        for i, l in enumerate(lines): self.b.append(f'<w:p><w:pPr><w:pStyle w:val="Code"/></w:pPr><w:r><w:t xml:space="preserve">{esc(l)}</w:t></w:r></w:p>')

    def toc(self):
        self.b.append('<w:p><w:r><w:fldChar w:fldCharType="begin" w:dirty="true"/></w:r><w:r><w:instrText xml:space="preserve"> TOC \\o "1-2" \\h \\z \\u </w:instrText></w:r><w:r><w:fldChar w:fldCharType="separate"/></w:r><w:r><w:t>Right-click and choose Update Field.</w:t></w:r><w:r><w:fldChar w:fldCharType="end"/></w:r></w:p>')

    def save(self, path, title):
        F = '<w:rFonts w:ascii="Calibri" w:hAnsi="Calibri" w:cs="Calibri" w:eastAsia="Calibri"/>'
        st = lambda i, n, ppr, rpr, extra="": f'<w:style w:type="paragraph" w:styleId="{i}"><w:name w:val="{n}"/><w:basedOn w:val="Normal"/>{extra}<w:qFormat/><w:pPr>{ppr}</w:pPr><w:rPr>{rpr}</w:rPr></w:style>'
        hd = lambda l, z, b, a: st(f"Heading{l}", f"heading {l}", f'<w:keepNext/><w:keepLines/><w:spacing w:before="{b}" w:after="{a}"/><w:outlineLvl w:val="{l-1}"/>', f'{F}<w:b/><w:color w:val="1757AC"/><w:sz w:val="{z}"/>', '<w:next w:val="Normal"/>')
        styles = (f'<w:styles {NS}><w:docDefaults><w:rPrDefault><w:rPr>{F}<w:sz w:val="22"/><w:lang w:val="en-GB"/></w:rPr></w:rPrDefault></w:docDefaults>'
                  '<w:style w:type="paragraph" w:default="1" w:styleId="Normal"><w:name w:val="Normal"/><w:qFormat/><w:pPr><w:spacing w:after="130" w:line="271" w:lineRule="auto"/></w:pPr></w:style>'
                  + hd(1, 32, 360, 140) + hd(2, 26, 260, 100) + hd(3, 23, 200, 80)
                  + st("Title", "Title", '<w:spacing w:before="2400" w:after="240"/>', f'{F}<w:b/><w:color w:val="1757AC"/><w:sz w:val="52"/>') + st("Front", "Front matter", '<w:keepNext/><w:spacing w:before="240" w:after="120"/>', '<w:b/><w:color w:val="1757AC"/><w:sz w:val="32"/>')
                  + st("Caption", "caption", '<w:spacing w:before="80" w:after="120" w:line="240" w:lineRule="auto"/>', '<w:color w:val="404040"/><w:sz w:val="19"/>') + st("TableText", "Table Text", '<w:spacing w:after="0" w:line="240" w:lineRule="auto"/>', '<w:sz w:val="19"/>')
                  + st("ListParagraph", "List Paragraph", '<w:spacing w:after="70"/>', "") + st("Code", "Code", '<w:shd w:val="clear" w:color="auto" w:fill="F3F3F3"/><w:spacing w:after="0" w:line="250" w:lineRule="auto"/>', '<w:rFonts w:ascii="Consolas" w:hAnsi="Consolas" w:cs="Consolas"/><w:sz w:val="18"/>') + "</w:styles>")
        lvl = lambda f, x: f'<w:multiLevelType w:val="hybridMultilevel"/><w:lvl w:ilvl="0"><w:start w:val="1"/><w:numFmt w:val="{f}"/><w:lvlText w:val="{x}"/><w:lvlJc w:val="left"/><w:pPr><w:ind w:left="500" w:hanging="300"/></w:pPr></w:lvl>'
        numb = f'<w:numbering {NS}><w:abstractNum w:abstractNumId="0">{lvl("bullet", "•")}</w:abstractNum>' + "".join(f'<w:abstractNum w:abstractNumId="{i}">{lvl("decimal", "%1.")}</w:abstractNum>' for i in range(1, self.lists)) + "".join(f'<w:num w:numId="{i+1}"><w:abstractNumId w:val="{i}"/></w:num>' for i in range(self.lists)) + "</w:numbering>"
        foot = f'<w:ftr {NS}><w:p><w:pPr><w:jc w:val="center"/></w:pPr><w:fldSimple w:instr=" PAGE "><w:r><w:t>1</w:t></w:r></w:fldSimple></w:p></w:ftr>'
        sect = '<w:sectPr><w:footerReference w:type="default" r:id="foot"/><w:pgSz w:w="11906" w:h="16838"/><w:pgMar w:top="1440" w:right="1440" w:bottom="1300" w:left="1440" w:header="700" w:footer="600" w:gutter="0"/><w:titlePg/></w:sectPr>'
        R, P = "http://schemas.openxmlformats.org/officeDocument/2006/relationships/", "application/vnd.openxmlformats-officedocument.wordprocessingml."; H = '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
        rel = lambda i, k, g: f'<Relationship Id="{i}" Type="{R}{k}" Target="{g}"/>'; RL = '<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">'
        with zipfile.ZipFile(path, "w", zipfile.ZIP_DEFLATED) as z:
            z.writestr("[Content_Types].xml", H + '<Types xmlns="http://schemas.openxmlformats.org/package/2006/content-types"><Default Extension="rels" ContentType="application/vnd.openxmlformats-package.relationships+xml"/><Default Extension="xml" ContentType="application/xml"/><Default Extension="png" ContentType="image/png"/>' + "".join(f'<Override PartName="/word/{n}.xml" ContentType="{P}{k}+xml"/>' for n, k in (("document", "document.main"), ("styles", "styles"), ("numbering", "numbering"), ("footer1", "footer"))) + '<Override PartName="/docProps/core.xml" ContentType="application/vnd.openxmlformats-package.core-properties+xml"/></Types>')
            z.writestr("_rels/.rels", H + RL + rel("d", "officeDocument", "word/document.xml") + '<Relationship Id="c" Type="http://schemas.openxmlformats.org/package/2006/relationships/metadata/core-properties" Target="docProps/core.xml"/></Relationships>')
            z.writestr("docProps/core.xml", H + f'<cp:coreProperties xmlns:cp="http://schemas.openxmlformats.org/package/2006/metadata/core-properties" xmlns:dc="http://purl.org/dc/elements/1.1/"><dc:title>{esc(title)}</dc:title></cp:coreProperties>')
            z.writestr("word/_rels/document.xml.rels", H + RL + rel("st", "styles", "styles.xml") + rel("nu", "numbering", "numbering.xml") + rel("foot", "footer", "footer1.xml") + "".join(rel(f"img{i}", "image", f"media/{n}") for i, (n, _) in enumerate(self.media, 1)) + "</Relationships>")
            z.writestr("word/styles.xml", H + styles); z.writestr("word/numbering.xml", H + numb); z.writestr("word/footer1.xml", H + foot)
            z.writestr("word/document.xml", H + f"<w:document {NS}><w:body>{''.join(self.b)}{sect}</w:body></w:document>")
            for n, d in self.media: z.writestr("word/media/" + n, d)
