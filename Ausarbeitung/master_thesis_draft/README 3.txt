MASTER THESIS DRAFT -- ENGLISH -- UPDATED 2 NOVEMBER 2026

REGISTERED TITLE
De Novo Design of Antimicrobial Peptides via cWAE-GANs: Evaluating the Influence
of Training Data Homology on Generative Models' Performance Metrics

START IN TEXSHOP
1. Open main.tex. Its first line selects LuaLaTeX.
2. Press Typeset (Cmd+T) to update the PDF. Typeset again for contents/references.
3. Edit Chapters/ and Appendices/ to write the thesis.
4. Edit metadata.tex for the student number and ACTUAL submission date.
   The registered deadline, 1 January 2027, is shown separately.
5. The italic text is optional writing guidance, not manuscript prose.
   Replace it while writing; draftnotesfalse in main.tex hides all prompts.
6. Add verified references to library.bib; use textcite or parencite in LaTeX.
   The bibliography now uses Biber and APA style.
7. For a full build, run build.command (LuaLaTeX, Biber, LuaLaTeX twice).
   This uses the installed MacTeX tools and requires no network access.
   It keeps temporary font/Biber files in .build-cache/ and changes no global
   settings. Use this script if TeXShop reports a Biber/Xcode-launcher error.
8. Add your own figures to Figures/. Figure/table lists update automatically.
   Support/figure_table_examples.tex contains commented reference snippets.
9. log_lua.txt records a main-text word-count estimate. Draft prompts, front
   matter, references and appendices are excluded. Main chapter headings count.

TWO REFERENCES, DIFFERENT ROLES
- Daniel's master thesis: six chapters, chapter hierarchy, Palatino-style typography (TeX Gyre Pagella),
  running heads, references followed by appendices, acknowledgements/declaration.
- JLU thesis template: 12 pt, 1.5 line spacing, A4, 3 cm left/right margins,
  4 cm top/bottom margins, APA bibliography/Biber, LuaLaTeX word counting,
  title-page metadata, dual THM/JLU logos, keywords page, abstract guidance, figure/table support,
  landscape/multi-page tables and draft declaration support.
- Your registration photograph: exact registered title, Philip Newman,
  programme, supervisor Prof. Dr. Franz Cemič, second examiner Fabian Tann,
  start 1 August 2026 and deadline 1 January 2027.

The thesis template belongs to a different JLU department (BWL XII), dated
2020. Its word-limit rule and legal wording are not established requirements
for Bioinformatics and Systems Biology. The 150--250-word abstract length is
retained as guidance, not a verified programme requirement. The declaration
must be checked against the programme's current wording before signing.
No 12,000-word target has been imposed. The supplied counter's division by
300 remains an informational normalised-page estimate, not a thesis limit.
Optional date-of-birth/contact fields are available in metadata.tex and hidden
by default; enable covercontactdetailstrue only if required for your programme.

MODEL TERMINOLOGY
The registered title says cWAE-GANs. The outline includes this framework.
Some available training code is named WAE but implements a ConditionalWGAN;
the current generator expects a 15-component condition vector. The Methods
prompts require verifying the final model's actual components and objectives.
The draft does not claim an encoder or reconstruction loss has been verified.

FILES
main.tex / main.pdf       Editable main document and compiled preview
metadata.tex             Verified title/metadata and remaining fields
Chapters/                Six project-specific chapters with writing prompts
Appendices/              Data/models, additional results and reproducibility
Frontmatter/             Cover, abstract, keywords, abbreviations and declaration
library.bib              Empty bibliography for your verified references
outline.txt              Full heading hierarchy
TEMPLATE_CHECKLIST.txt   Component-by-component integration record
SOURCE_NOTES.txt         Evidence and unresolved scientific provenance
Support/                 Word counting and practical figure/table examples
build.command            Complete MacTeX build sequence

No scientific prose, sample results or bibliography entries from either example
were copied. The draft is a structure for writing, not a completed thesis.

ATTRIBUTION
The document now uses KOMA-Script scrbook, as in the corrected JLU thesis
template. The THM and JLU logos are copied unchanged from Daniel's supplied
project. His scientific text and results have not been copied. Its word-count feature
was reimplemented for current LuaLaTeX because the original depends on obsolete
ConTeXt character tables absent from the installed TeX distribution.
That template credits Jella Pfeiffer and Pascal Hessler (2019/2020).
Its unrelated example content and department/address were not imported.

CORRECTED JLU REFERENCE (2 NOVEMBER 2026)
The thesis template replaces the mistakenly supplied seminar template.
Applied: scrbook with small serif headings, single-sided A4 layout, 12 pt,
3/4 cm margins, single-spaced front matter and 1.5-spaced main text, bold
running heads, contents entries for lists/references, keywords and abbreviations.
Daniel's six-chapter organisation and the user's adapted research outline remain.
The cover follows Daniel's THM-left/JLU-right arrangement, using his logo files.
The superseded seminar template is no longer the active formatting reference.
