// Tamsin Hollow demo store: cart, drawer and variant pricing. Vanilla JS, no network calls.
(function () {
  "use strict";
  var CART_KEY = "tamsin-hollow-cart";
  var FREE_SHIPPING_THRESHOLD = 75;
  var FLAT_SHIPPING = 6.95;

  function $(sel, root) { return (root || document).querySelector(sel); }
  function $all(sel, root) { return Array.prototype.slice.call((root || document).querySelectorAll(sel)); }
  function money(n) { return "$" + n.toLocaleString("en-US", { minimumFractionDigits: 2, maximumFractionDigits: 2 }); }
  function parseMoney(t) { return parseFloat(String(t).replace(/[^0-9.]/g, "")); }
  function el(tag, text, cls) {
    var e = document.createElement(tag);
    if (text != null) e.textContent = text;
    if (cls) e.className = cls;
    return e;
  }

  function loadCart() {
    try {
      var raw = window.localStorage.getItem(CART_KEY);
      var items = raw ? JSON.parse(raw) : [];
      return Array.isArray(items) ? items : [];
    } catch (e) { return []; }
  }
  function saveCart(items) {
    try { window.localStorage.setItem(CART_KEY, JSON.stringify(items)); } catch (e) { /* storage unavailable */ }
  }
  function count(items) { return items.reduce(function (n, i) { return n + i.qty; }, 0); }
  function subtotal(items) { return items.reduce(function (n, i) { return n + i.price * i.qty; }, 0); }
  function shipping(sub) { return sub === 0 || sub > FREE_SHIPPING_THRESHOLD ? 0 : FLAT_SHIPPING; }

  function renderCount(items) {
    var c = $("#cart-count");
    if (c) c.textContent = String(count(items));
  }

  function renderDrawer(items) {
    var list = $("#drawer-items");
    if (!list) return;
    list.textContent = "";
    items.forEach(function (i) {
      var li = el("li");
      var left = el("div");
      left.appendChild(el("strong", i.title));
      left.appendChild(el("div", i.variant, "fine"));
      left.appendChild(el("div", "Qty " + i.qty, "fine"));
      li.appendChild(left);
      li.appendChild(el("span", money(i.price * i.qty)));
      list.appendChild(li);
    });
    $("#drawer-empty").hidden = items.length > 0;
    $("#drawer-subtotal").textContent = money(subtotal(items));
  }

  function openDrawer() {
    var d = $("#cart-drawer");
    if (!d) return;
    renderDrawer(loadCart());
    d.hidden = false;
    $("#drawer-overlay").hidden = false;
  }
  function closeDrawer() {
    var d = $("#cart-drawer");
    if (!d) return;
    d.hidden = true;
    $("#drawer-overlay").hidden = true;
  }

  function refresh() {
    var items = loadCart();
    renderCount(items);
    renderDrawer(items);
    return items;
  }

  // ----- product page -----
  function currentRow() {
    var selects = $all(".option-select");
    var rows = $all("#price-table tbody tr");
    for (var r = 0; r < rows.length; r++) {
      var cells = $all("td", rows[r]);
      var ok = selects.every(function (s, idx) { return cells[idx].textContent.trim() === s.value; });
      if (ok) return rows[r];
    }
    return null;
  }
  function updatePrice() {
    var row = currentRow();
    $all("#price-table tbody tr").forEach(function (r) { r.classList.toggle("selected", r === row); });
    if (row) {
      var cells = $all("td", row);
      $("#price").textContent = cells[cells.length - 1].textContent.trim();
    }
  }
  function addToCart() {
    var row = currentRow();
    if (!row) return;
    var cells = $all("td", row);
    var qty = Math.max(1, Math.min(10, parseInt($("#quantity").value, 10) || 1));
    var variant = $all(".option-select").map(function (s) { return s.value; }).join(" / ");
    var id = location.pathname;
    var items = loadCart();
    var found = items.filter(function (i) { return i.id === id && i.variant === variant; })[0];
    if (found) { found.qty += qty; }
    else {
      items.push({ id: id, title: $("#product-title").textContent.trim(), variant: variant,
                   price: parseMoney(cells[cells.length - 1].textContent), qty: qty, url: id });
    }
    saveCart(items);
    refresh();
    $("#add-status").textContent = "Added to cart.";
    openDrawer();
  }

  // ----- cart page -----
  function renderCartPage() {
    var body = $("#cart-body");
    if (!body) return;
    var items = loadCart();
    $("#cart-empty").hidden = items.length > 0;
    $("#cart-contents").hidden = items.length === 0;
    body.textContent = "";
    items.forEach(function (i, idx) {
      var tr = el("tr");
      var first = el("td");
      var a = el("a", i.title); a.href = i.url;
      first.appendChild(a);
      first.appendChild(el("div", i.variant, "fine"));
      tr.appendChild(first);
      tr.appendChild(el("td", money(i.price)));
      var q = el("td");
      var input = document.createElement("input");
      input.type = "number"; input.min = "1"; input.max = "10"; input.value = String(i.qty);
      input.setAttribute("aria-label", "Quantity for " + i.title);
      input.addEventListener("change", function () {
        var cart = loadCart();
        cart[idx].qty = Math.max(1, Math.min(10, parseInt(input.value, 10) || 1));
        saveCart(cart); refresh(); renderCartPage();
      });
      q.appendChild(input);
      tr.appendChild(q);
      tr.appendChild(el("td", money(i.price * i.qty)));
      var rm = el("td");
      var btn = el("button", "Remove", "icon-button");
      btn.type = "button";
      btn.addEventListener("click", function () {
        var cart = loadCart(); cart.splice(idx, 1); saveCart(cart); refresh(); renderCartPage();
      });
      rm.appendChild(btn);
      tr.appendChild(rm);
      body.appendChild(tr);
    });
    var sub = subtotal(items);
    $("#cart-subtotal").textContent = money(sub);
    $("#cart-shipping").textContent = money(shipping(sub));
  }

  // ----- checkout stub -----
  function renderCheckout() {
    var list = $("#summary-items");
    if (!list) return;
    var items = loadCart();
    $("#checkout-empty").hidden = items.length > 0;
    $("#order-summary").hidden = items.length === 0;
    list.textContent = "";
    items.forEach(function (i) {
      var li = el("li");
      li.appendChild(el("span", i.qty + " x " + i.title + " (" + i.variant + ")"));
      li.appendChild(el("span", money(i.price * i.qty)));
      list.appendChild(li);
    });
    var sub = subtotal(items), ship = shipping(sub);
    $("#summary-subtotal").textContent = money(sub);
    $("#summary-shipping").textContent = money(ship);
    $("#summary-total").textContent = money(sub + ship);
  }

  document.addEventListener("DOMContentLoaded", function () {
    refresh();
    var link = $("#cart-link");
    if (link) link.addEventListener("click", function (e) { e.preventDefault(); openDrawer(); });
    var close = $("#drawer-close");
    if (close) close.addEventListener("click", closeDrawer);
    var overlay = $("#drawer-overlay");
    if (overlay) overlay.addEventListener("click", closeDrawer);
    $all(".option-select").forEach(function (s) { s.addEventListener("change", updatePrice); });
    var add = $("#add-to-cart");
    if (add) { add.addEventListener("click", addToCart); updatePrice(); }
    renderCartPage();
    renderCheckout();
  });
})();
