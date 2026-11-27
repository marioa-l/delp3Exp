// Figure: the two sampling approaches over the same scenario space.
//
// Left  — scenario-based (SamplEM): each draw is one scenario and contributes
//         its own probability.
// Right — subprogram-based (SamplAM): the space partitions into regions that
//         induce the same subprogram, so each draw contributes the summed
//         probability of a whole region.
//
// The scenarios sit at the same positions in both panels, so the right panel
// reads as a partition of the left one. Sized for a full-width figure: large
// circles, type that stays legible once the slide is scaled to the column,
// and margins of 0.3 in (export with pdfcrop to drop the rest). Every element
// is a native shape, so the diagram stays editable.
//
//   node sampling/approaches_to_pptx.js <out.pptx>

const pptxgen = require("pptxgenjs");

const INK     = "1B1D21";
const MUTED   = "4A4E55";
const SPACE   = "EDEFF2";   // the scenario space
const EDGE    = "333333";
const EM      = "0072B2";   // scenario sampling
const AM      = "D55E00";   // subprogram sampling
const DOT     = "FFFFFF";
const FONT    = "Arial";

const out = process.argv[2] || "images/enfoques.pptx";

const pres = new pptxgen();
pres.layout = "LAYOUT_WIDE";          // 13.33 x 7.5 in
pres.title = "Sampling approaches";
const s = pres.addSlide();

const SW = 13.33, M = 0.3;            // slide width, outer margin
const GAP = 0.4;                      // between the two panels
const PW = (SW - 2 * M - GAP) / 2;    // panel width
const D = 4.9;                        // circle diameter
const CY = 0.85;                      // circle top
const panelX = [M, M + PW + GAP];
const circleX = panelX.map(x => x + (PW - D) / 2);
const [LX, RX] = circleX;

const DOT_D = 0.62, DOT_FS = 18;      // scenario dots
const TITLE_FS = 28, WEDGE_FS = 24, NAME_FS = 24, RULE_FS = 20;

// ---------------------------------------------------------------- helpers
// a scenario, drawn as a dot; `on` marks it as drawn by the sampler
const dot = (cx, cy, i, on, accent, name) => {
  s.addShape(pres.ShapeType.ellipse, {
    x: cx - DOT_D / 2, y: cy - DOT_D / 2, w: DOT_D, h: DOT_D,
    fill: { color: on ? accent : DOT },
    line: { color: on ? accent : "9AA0A6", width: on ? 2 : 1.25 },
    objectName: name,
  });
  s.addText([{ text: "σ" }, { text: String(i), options: { subscript: true } }], {
    x: cx - 0.45, y: cy - 0.22, w: 0.9, h: 0.44, isTextBox: true, margin: 0,
    fontFace: FONT, fontSize: DOT_FS, color: on ? "FFFFFF" : INK,
    align: "center", valign: "middle", objectName: name + "-t",
  });
};

// Scenarios in polar coordinates about the centre (screen angles, clockwise
// from 3 o'clock), each inside one wedge, on or near its bisector and short of
// the rim, where the wedge labels go. Checked to keep dots 0.76 in apart and
// at least 0.38 in from a wedge boundary. [angle in degrees, radius as a
// fraction of D]
const P = [
  [337.5, 0.26], [ 18, 0.30], [ 45, 0.17], [120, 0.31],
  [120, 0.155], [180, 0.31], [180, 0.155], [232.5, 0.27],
  [285, 0.31], [285, 0.155], [ 68, 0.31],
];
const at = (x0, p) => {
  const a = p[0] * Math.PI / 180;
  return [x0 + D / 2 + p[1] * D * Math.cos(a),
          CY + D / 2 + p[1] * D * Math.sin(a)];
};

// ============================================ left: scenario-based sampling
s.addShape(pres.ShapeType.ellipse, {
  x: LX, y: CY, w: D, h: D,
  fill: { color: SPACE }, line: { color: EDGE, width: 2 }, objectName: "space-left",
});
const drawnLeft = new Set([0, 2, 5, 9]);          // σ1, σ3, σ6, σ10
P.forEach((p, i) => {
  const [cx, cy] = at(LX, p);
  dot(cx, cy, i + 1, drawnLeft.has(i), EM, `l-dot-${i}`);
});

// ====================================== right: subprogram-based sampling
// Wedges partition the space: each is the set of scenarios inducing one
// subprogram. Drawing one wedge collects the probability of all of them.
// Each wedge is as wide as the scenarios it holds need: 45° for one, 60° for
// two, 90° for three.
const wedges = [
  { from: 315, to: 360, label: "1" },
  { from: 0,   to:  90, label: "2" },
  { from: 90,  to: 150, label: "3" },
  { from: 150, to: 210, label: "4" },
  { from: 210, to: 255, label: "5" },
  { from: 255, to: 315, label: "6" },
];
const picked = 2;                                 // 𝒫³, holding σ4 and σ5
wedges.forEach((w, i) => {
  s.addShape(pres.ShapeType.pie, {
    x: RX, y: CY, w: D, h: D,
    angleRange: [w.from, w.to],
    fill: { color: i === picked ? AM : SPACE, transparency: i === picked ? 20 : 0 },
    line: { color: EDGE, width: 1.5 },
    objectName: `wedge-${i}`,
  });
});
P.forEach((p, i) => {
  const [cx, cy] = at(RX, p);
  dot(cx, cy, i + 1, false, AM, `r-dot-${i}`);
});
// labels inside each wedge, near the rim (outside the ring of scenarios)
wedges.forEach((w, i) => {
  const mid = ((w.from + w.to) / 2) * Math.PI / 180;
  const r = D * 0.43;
  const cx = RX + D / 2 + r * Math.cos(mid);
  const cy = CY + D / 2 + r * Math.sin(mid);
  s.addText([{ text: "𝒫" }, { text: w.label, options: { superscript: true } }], {
    x: cx - 0.4, y: cy - 0.24, w: 0.8, h: 0.48, isTextBox: true, margin: 0,
    fontFace: FONT, fontSize: WEDGE_FS, bold: true,
    color: i === picked ? "FFFFFF" : MUTED,
    align: "center", valign: "middle", objectName: `wedge-label-${i}`,
  });
});

// ================================================================ labels
const title = (x, runs, key) => s.addText(runs, {
  x: x - 0.4, y: 0.18, w: D + 0.8, h: 0.5, isTextBox: true, margin: 0,
  fontFace: FONT, fontSize: TITLE_FS, color: INK, align: "center", valign: "middle",
  objectName: key,
});
title(LX, [{ text: "Scenario space 2" }, { text: "E", options: { superscript: true } }],
      "space-name-left");
title(RX, [{ text: "Subprogram space 2" }, { text: "Γ", options: { superscript: true } }],
      "space-name-right");

const caption = (x, tag, name, rule, color, key) => {
  s.addText([{ text: `(${tag})  `, options: { bold: true } },
             { text: name, options: { bold: true, color } }], {
    x: x, y: CY + D + 0.2, w: PW, h: 0.42, isTextBox: true, margin: 0,
    fontFace: FONT, fontSize: NAME_FS, color: INK, align: "center",
    objectName: key + "-name",
  });
  s.addText(rule, {
    x: x, y: CY + D + 0.66, w: PW, h: 0.8, isTextBox: true, margin: 0,
    fontFace: FONT, fontSize: RULE_FS, color: MUTED, align: "center", valign: "top",
    objectName: key + "-rule",
  });
};
caption(panelX[0], "a", "scenario-based  (SamplEM)", [
  { text: "draw σ, build the induced 𝒫" },
  { text: "σ", options: { superscript: true } },
  { text: ",", options: { breakLine: true } },
  { text: "add ℰ(σ) to the interval" },
], EM, "left");
caption(panelX[1], "b", "subprogram-based  (SamplAM)", [
  { text: "draw a subprogram, add the summed", options: { breakLine: true } },
  { text: "mass Σ ℰ(σ) of every σ inducing it" },
], AM, "right");

// between the panels
s.addShape(pres.ShapeType.line, {
  x: SW / 2, y: CY + 0.3, w: 0, h: D - 0.6,
  line: { color: "B9BCC0", width: 1.5, dashType: "dash" },
  objectName: "divider",
});

pres.writeFile({ fileName: out }).then(f => console.log("wrote", f));
