/* ecosim-edit
{"name": "remove-add-to-cart", "kind": "mechanical", "expected": "worse", "pages": ["/products/*.html"],
 "description": "Mechanical check (4b): the Add to cart button is removed. Options and quantity stay. The outcome changes mechanically because the control is gone, so this only checks the plumbing."}
*/
var b = document.getElementById("add-to-cart");
if (b) b.remove();
