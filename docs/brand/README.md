# Wairu visual identity

[Documentation](../README.md) / Identity · [Vector sheet](identity.svg) · [Print PDF](identity.pdf) · [PNG](identity.png)

![Wairu identity sheet with the profile, the condor hidden between two currents, the star, a reduced icon, colors and type](identity.svg)

## The name and the idea

**Wairu is a neologism.** The creator adapted *Waira* or *Wayra*, drawing
on South American Indigenous mythology and the Quechua word *wayra*,
meaning wind. In the project’s own story, Wairu is a wind-like spirit that
whispers knowledge to people.

The [Cusco Quechua glossary, p. 83](https://www.culturacusco.gob.pe/wp-content/uploads/2025/07/Material_linguistico_QUECHUA_GLOSARIO_BASICO.pdf#page=83)
gives the meaning of *wayra*. The spelling *Waira* also appears in
[Universidad Nacional de Córdoba’s account of Waira Puka](https://editoriales.facultades.unc.edu.ar/index.php/publicacionesffyh/es/catalog/book/228).
The spirit, the name **Wairu** and the emblem are creative interpretations
for this project. Attribute the story to the project when retelling it.

## The mark

Follow the upper current from the left. The gap below it opens into the
wing, head and beak of a condor. The lower current resolves into a face
with a closed eye. A four-point star gives the whispered idea a visible
destination. The space between the shapes is part of the drawing.

The selected concept was F1. Its production artwork uses editable Bézier
paths and custom outlined lettering. No external fonts or images are
required to render the logo. The long left contour is complete in the
master, even when a poster crops it.

## Choose a file

| Application | Vector | Raster |
|---|---|---|
| Plum signature for dark interfaces | [Dark SVG](wairu-dark.svg) | [1440 × 400](wairu-dark.png) |
| Paper signature for light interfaces | [Light SVG](wairu-light.svg) | [1440 × 400](wairu-light.png) |
| Transparent mark on plum | [Apricot and clay](mark.svg) | [PNG](mark.png) |
| Transparent mark for print or pale surfaces | [Single ink](mark-ink.svg) | [PNG](mark-ink.png) |
| Rounded app tile | [Full](icon.svg) · [Small](icon-small.svg) | [512](icon.png) · [256](icon-256.png) · [128](icon-128.png) · [64](icon-64.png) · [48](icon-48.png) · [32](icon-32.png) · [16](icon-16.png) |
| Repository preview or link card | [Social SVG](social.svg) | [1280 × 640](social.png) |

![Light signature](wairu-light.svg)

## Applying the identity

- **Space.** Keep at least one star width of clear space around the standalone
  symbol. Preserve the divider and spacing in the horizontal signatures.
  At widths below 300 px, prefer the icon and a plain text name.
- **Scale.** Use the simplified icon through 48 px. Its wider openings,
  larger star and fewer feather cuts keep the silhouette recognizable.
  Reserve the full mark for larger sizes.
- **Background.** Use the supplied signature on a busy page. For one-color
  work use the single-ink paths. Keep the negative space transparent and
  the face looking right. Avoid added outlines, glows or drop shadows.
- **Type.** The drawn wordmark is reserved for the name. The technical
  illustrations use Lato for prose and DejaVu Sans Mono for commands,
  identifiers and measurements. In HTML or Markdown, let the reader’s
  preferred text faces take precedence.
- **Access.** Use “Wairu” as the logo’s alternative text. Use empty alt
  text for a repeated decorative mark. In diagrams, label the action or
  state directly and include the decision in the surrounding prose.

| Color | Hex | Use |
|---|---|---|
| Plum | `#300822` | Signature field, headings, deep paths |
| Apricot | `#FF9D56` | Face and lettering on plum |
| Clay | `#D95C1E` | Lower current, emphasis in large shapes |
| Sky | `#A7E7FA` | Recorded evidence, confirmation on a dark field |
| Ink | `#170F26` | Reading text on light surfaces |
| Paper | `#FFF7ED` | Warm reading surface |
| Brick | `#A43713` | Small emphasis text on paper |

## Voice

Lead with what the person can do. Name the command, describe what they
will see, and show how to check it. A useful recovery message says
“The edit was saved. Run `wairu-next turn diff TURN` to review it before
resuming.” When an outcome is unknown, say what remains uncertain and
what a retry could repeat.

## Exporting

Keep SVG as the master. For example, with VectorCraft CLI available, run
this from the repository root to export a small icon at its target size.

```sh
vectorcraft-cli convert docs/brand/icon-small.svg icon-32.png --width 32
```

Inspect the result at 100% on both light and dark surfaces. For a technical
plate, check the title, text baseline, line breaks and accessible description
after export. Include a text equivalent in the guide that uses it.
