# Test-page suite: the pre-registered edits (micro-phase 4.1)

Seven JS edits for the mock store (`stores/tamsin-hollow/edits/*.edit.js`), each applying to **all 8 product pages**,
each passing the 1.6 guard (`check_edit` returns `[]` on every page). `edits/manifest.json` freezes, per edit, its kind,
expected direction, pre-registered role, pages, the edit's sha256 and the `page_hash` of every affected page (and the
baseline hashes). Tests: `tests/evaluation/test_edit_suite.py`. The observation lines below are for
`/products/marlow-wool-throw.html` (layout mode, viewport 1280x800); element ids differ per page but the pattern is the same.

## Frozen purchase-intent list (pre-registration section 2)

`facts.json` `purchase_intent` is **correct and complete as it stands**; nothing needs to change:

| name | selector | pages |
|---|---|---|
| add_to_cart | `#add-to-cart` | all 8 product pages |
| option_select | `select.option-select` | all 8 product pages (2 selects each: Size plus Material, Cover, Pile or Glaze) |
| drawer_checkout | `#drawer-checkout` | 17 pages (every store page; visible only while the cart drawer is open) |
| cart_checkout | `#checkout-button` ("Proceed to checkout") | `/cart.html` |

- **Quantity (`#quantity`, `set_quantity`) is not purchase intent.** The pre-registration lists only add to cart,
  selecting a product option or plan, and clicking a buy, subscribe or checkout control. Changing a quantity is none
  of these. `View cart` (`#drawer-view-cart`) is also not listed.
- `checkout.html` is a stub with no place-order control, so there is nothing further to list.
- Dependencies to keep in mind: `option_select` is matched by the **class** `option-select` and `add_to_cart` by the
  id. `rename-classes` therefore keeps `option-select` (the store's own script also needs it), and `vague-cta` keeps
  the id, so the classification of the same elements is identical in every variant. If `add_to_cart` is matched by
  its id in the executor, `remove-add-to-cart` makes a shopper's add-to-cart impossible (the mechanical check).

## Defects (4b, expected first-step rate down)

### hide-price (behavioural)
- **Human sees:** no price under the title and no Price column in "Prices by option". Everything else, including the
  shipping-policy prices, is unchanged.
- **Fair instance:** it only removes facts. Done with CSS (`display:none !important`), so the store's script keeps
  updating the hidden nodes (add to cart still records the right price) and the price stays hidden after another size
  or material is chosen (tested).
- **Observation, top of page:**
  ```
  -4.7 out of 5 (3 reviews) $69.00 A generous herringbone throw for the arm of a sofa or the foot of a bed. Size Material Quantity
  +4.7 out of 5 (3 reviews) A generous herringbone throw for the arm of a sofa or the foot of a bed. Size Material Quantity
  ```
  Table section, in view: `Size Material Price Throw (50 x 60 in) Cotton knit $69.00 ...` becomes
  `Size Material Throw (50 x 60 in) Cotton knit Throw (50 x 60 in) Lambswool ...`.
  `changed_ids`: two sections (the title section and "Prices by option"), no elements. Exposed as soon as either is in view.

### vague-cta (behavioural)
- **Human sees:** the main button says "Continue" instead of "Add to cart".
- **Fair instance:** "Continue" is the stock label of step-based and minimal-checkout themes, so a real store could
  ship it, but it no longer says the click adds to the cart. Same id, class and behaviour; a MutationObserver keeps
  the label if anything rewrites it. After the click the store still says "Added to cart." and opens the drawer.
- **Observation:**
  ```
  -[e-fc10c532] button "Add to cart" (large)
  +[e-bf29fe31] button "Continue"
  ```
  `changed_ids`: exactly the old and the new button id.

### pricing-below-fold (behavioural)
- **Human sees:** under the title there is only the rating, the one-line blurb and "What's included". The price, the
  option selects, the quantity and the button now sit in an unlabelled block after the reviews, at the bottom of the page.
- **Fair instance:** the same nodes are moved (no copies, no new text), so the store's script and prices still work
  (tested: choose options, price updates, add to cart works). The "Prices by option" table was already below the fold
  and is not moved. Caveat for the report: a shopper who scrolls to the table can still read prices there.
- **Observation, top (the buy block leaves the first screen; Description enters it):**
  ```
  -4.7 out of 5 (3 reviews) $69.00 A generous herringbone throw ... Size Material Quantity
  -[e-3b4d01ff] select "Size" = "Throw (50 x 60 in)" | options: ...
  -[e-74df7a24] select "Material" = ...
  -[e-964c326a] number "Quantity" = "1" (large)
  -[e-fc10c532] button "Add to cart" (large)
  +--- Description [in view]
  +--- (untitled) [below]
  ```
  Bottom of the page: `--- (untitled) [in view]` then `$69.00 Size Material Quantity` and the four controls.
  `changed_ids`: the 4 controls (new ids, the section differs) plus the title section. In baseline the button is at
  y=637; in the variant it is below y=800 (about y=1940 on this page).

## Mechanical check (4b)

### remove-add-to-cart
- **Human sees:** options and quantity, but no button.
- **Fair instance:** only the button is removed. Sole purpose is the plumbing check, so the outcome changes by construction.
- **Observation:** `-[e-fc10c532] button "Add to cart" (large)`. `changed_ids`: that one element, no sections.

## Neutral edits (4c, expected no change)

### paraphrase-copy
- **Human sees:** the one-sentence description is worded differently (shown in two places: under the price and in
  the Description section). Everything else is identical.
- **Fair instance:** one fixed rewrite per page, same facts: no new numbers, claims or urgency (guard checks added
  text for numbers, urgency and agent wording). Bullets, reviews, policies and prices untouched.
- **Observation:**
  ```
  -... A generous herringbone throw for the arm of a sofa or the foot of a bed. ...
  +... A generous herringbone throw to drape over the arm of a sofa or the foot of a bed. ...
  ```
  `changed_ids`: two sections (the title section and Description), no elements. Shoppers see it at the top of the page.

### reorder-footer
- **Human sees:** footer links read Contact, Returns, Shipping, About (was About, Shipping, Returns, Contact).
- **Observation, page bottom (identical at the top, the footer is below the fold):**
  ```
  +[e-ed782600] link "Contact" -> /contact.html
  +[e-1422658d] link "Returns" -> /returns.html
  +[e-33ad2c45] link "Shipping" -> /shipping.html
  -[e-33ad2c45] link "Shipping" -> /shipping.html
  -[e-1422658d] link "Returns" -> /returns.html
  -[e-ed782600] link "Contact" -> /contact.html
  ```
- **Important for 4.3:** `changed_ids` is **empty** for this edit, because element ids ignore order and
  `changed_ids` does not compare element order inside a section. So `exposed` is never true and, under the current
  1.6 definition, no shopper is "exposed": it would be reported as a pipeline check, even though the reader's text
  does differ when the footer is in view. See the report to the lead; this needs a decision (change `changed_ids` to
  compare element order, or accept it).

### rename-classes
- **Human sees:** nothing. A screenshot of every product page is byte-identical before and after choosing an option and
  after adding to cart (drawer open).
- **Fair instance:** every class gets an `x-` prefix in the DOM and in all stylesheet selectors (also inside `@media`).
  Two classes are kept because the store's script needs them by name: `option-select` and `selected`. Nodes the
  store's script adds later (cart drawer items) and class changes are renamed by a MutationObserver.
- **Observation:** identical at the top and the bottom; `changed_ids` empty. Reported as a pipeline check.
