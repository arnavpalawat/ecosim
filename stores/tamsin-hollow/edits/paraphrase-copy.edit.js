/* ecosim-edit
{"name": "paraphrase-copy", "kind": "neutral", "expected": "none", "pages": ["/products/*.html"],
 "description": "Neutral (4c): the one-sentence product description (shown twice, under the price and in the Description section) is reworded on each page. Same facts, same product features, no new numbers, claims or urgency. The bullet lists, reviews, policies and every price are untouched. One fixed rewrite per page, so running it twice gives the same text."}
*/
var COPY = {
  "/products/dune-gradient-print.html":
    "Sand, clay and blush fade into a sunrise gradient that is gentle enough for a bedroom yet strong enough for a hallway.",
  "/products/fern-study-print.html":
    "A single fern frond, caught as it unfurls, drawn as a botanical study on a warm off-white ground.",
  "/products/fieldstone-flatweave-rug.html":
    "A low-profile rug in stone and ivory that vacuums easily and layers well.",
  "/products/harbor-lines-print.html":
    "Gentle horizontal bands of sea-glass colour, inspired by the quiet edge of a harbour when the tide is low.",
  "/products/hearth-stoneware-mug.html":
    "A stoneware mug that looks hand-glazed, with a thumb-sized handle and a weighted base.",
  "/products/marlow-wool-throw.html":
    "A generous herringbone throw to drape over the arm of a sofa or the foot of a bed.",
  "/products/oatfield-linen-pillow.html":
    "A relaxed pillow with a soft texture, in a natural oat shade. Unzip the cover to wash it.",
  "/products/ridgeline-stripe-pillow.html":
    "Broad woven stripes in slate and cream, designed to sit alongside solid colours."
};
var text = COPY[location.pathname];
if (text) {
  var targets = [document.querySelector(".product-info .blurb"), document.querySelector("#description > p")];
  targets.forEach(function (el) { if (el && el.textContent !== text) el.textContent = text; });
}
