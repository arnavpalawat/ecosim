/* ecosim-edit
{"name": "reorder-footer", "kind": "neutral", "expected": "none", "pages": ["/products/*.html"],
 "description": "Neutral (4c): the footer links are shown in the order Contact, Returns, Shipping, About instead of About, Shipping, Returns, Contact. Same links, same text. The target order is fixed, so running it twice gives the same result."}
*/
var ul = document.querySelector("#site-footer .footer-links");
if (ul) {
  var ORDER = ["/contact.html", "/returns.html", "/shipping.html", "/about.html"];
  var rank = function (li) {
    var a = li.querySelector("a");
    var i = ORDER.indexOf(a ? a.getAttribute("href") : "");
    return i < 0 ? ORDER.length : i;
  };
  Array.prototype.slice.call(ul.children).sort(function (x, y) { return rank(x) - rank(y); })
    .forEach(function (li) { ul.appendChild(li); });
}
