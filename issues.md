
# Typos in PropBank

PropBank's ~11,000+ frame files were edited over two decades by human annotators, and a tiny handful contain raw XML typos:

check.xml (mismatched tag): Inside one of the <example> sentences, an annotator opened an <arg> tag and accidentally closed it with </rel> instead of </arg>. Because <example> blocks appear after the <roles> definitions, the actual ARG0/ARG1 role descriptions in check.xml are still completely intact.

rend.xml (invalid token): Usually triggered by an unescaped & (e.g., & instead of &amp;) or a stray control character on that line.

Python's built-in xml.etree.ElementTree is a strict parser—it halts the entire loop on the first malformed file it encounters.

Fix:
propbank-frames/frames/check.xml (Line 304): Change the closing </rel> at the end of the <arg ...> line to </arg>.

propbank-frames/frames/rend.xml (Line 38, Column 40): Replace the stray unescaped & (or invalid symbol) at column 40 with &amp; (or delete it, since it sits inside an <example> text block rather than the role definitions).


# Incompatible between dataset and propbank frame

* Light Verbs (*.LV, e.g., have.LV, take.LV, make.LV):
* Non-Verbs & Auxiliaries (ADJ, NOUN, AUX):
* Informal Web Contractions (gonna.01, wanna.01, gotta.01):
* Zero-Argument Predicates (len(gold_arguments) == 0):
* The Column-Alignment Trap (Crucial Parser Bug to Avoid):
* Reference & Continuation Tags (R-ARG*, C-ARG*):