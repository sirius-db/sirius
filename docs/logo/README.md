# Sirius logos

The full light and dark wordmarks use the same `615 × 206` canvas, lettering,
and dog artwork bounds. The light version preserves its black nose and white
muzzle; it is not a colour inversion of the dark dog.

## GitHub README

The [project README](../README.md) selects the black light logo or white dark
logo using GitHub's `#gh-light-mode-only` and `#gh-dark-mode-only` theme links.
These follow GitHub's selected appearance, including when it differs from the
system theme.

An SVG loaded through `<img>` cannot inherit the surrounding page's text colour.
GitHub README rendering does not allow the custom CSS needed to apply a mask,
so the README uses the images' fixed black and white fills.

## Following text colour on a website

Where custom CSS is supported, use the same assets as alpha masks. Their opaque
shapes take `currentColor`; transparent details show the page background.
The mask preserves the light dog's original details and the shared spacing.

```html
<span class="sirius-logo" role="img" aria-label="Sirius"></span>
```

The following example assumes the stylesheet is beside the SVG files. Set
`data-theme="dark"` on the root HTML element when the site's dark theme is active.
The logo then inherits the surrounding text colour in either theme.

```css
:root {
  --sirius-wordmark: url("sirius_light_full.svg");
}

:root[data-theme="dark"] {
  --sirius-wordmark: url("sirius_dark_full.svg");
}

.sirius-logo {
  display: inline-block;
  width: 240px;
  max-width: 100%;
  aspect-ratio: 615 / 206;
  background-color: currentColor;
  -webkit-mask: var(--sirius-wordmark) center / contain no-repeat;
  mask: var(--sirius-wordmark) center / contain no-repeat;
}
```
