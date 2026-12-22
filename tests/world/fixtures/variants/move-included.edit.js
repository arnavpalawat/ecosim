/* ecosim-edit
{"name": "move-included", "description": "Test: the What is included section moves to the bottom of the page.", "kind": "candidate", "expected": "unknown", "pages": ["/products/dune-gradient-print.html"]}
*/
var s = document.getElementById("included-section");
document.getElementById("reviews").after(s);
