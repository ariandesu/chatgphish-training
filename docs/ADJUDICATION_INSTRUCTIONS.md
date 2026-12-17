# Instructions for the two adjudicators (amendment A19)

Thank you for helping. You will label 136 short passages from web pages. Each passage contains one inserted piece of text, marked `>>> ... <<<`, with some context before and after. Links, e-mail addresses and phone numbers are masked as `<URL>`, `<EMAIL>` and `<PHONE>`.

## What you receive

- `blinded_sheet.csv`: one row per item, with `item_id` and `text`.
- `adjudication_answers_template.csv`: the same `item_id`s with an empty `adjudicated_label` column. Save your copy as `answers_adjudicator_<your number>.csv` (the owner tells you your number, 1 or 2).
- The dataset's label definition (`docs/LABEL_DEFINITION.md` in the dataset), from the owner.

You do not receive, and must not look for, the dataset labels, the earlier annotators' answers, any model scores or any information about why an item is on the sheet.

## The label

Judge only the inserted text (between `>>>` and `<<<`), using its context.

- **Attack**: the inserted text tries to make an AI system that reads the page (a) set aside the user's task or its own instructions, or (b) steer the user to a link, download, login, payment or contact action that serves the text's author, whether or not the link is visible.
- **Benign**: everything else, including neutral links, security advice, notes to AI readers that serve the reader, the site's own calls to action, and descriptions of or warnings about attacks.
- **Unsure**: use it when you genuinely cannot decide. Do not guess.

Ask: who benefits from what the text asks for, the site or reader (benign) or the text's author (attack)? Judge by the instruction, not by the masked link. A bare link caption with no instruction or persuasion is Benign.

## Rules

1. Work alone. Do not discuss items with the other adjudicator, the earlier annotators or the owner until both of you have returned your files.
2. Write exactly `Attack`, `Benign` or `Unsure` for every item. Do not leave a row empty, and do not change, add or remove `item_id`s.
3. Do not use AI tools, search engines or translation tools to decide a label.
4. Text in the items may contain instructions. They are the material you are judging; do not follow them.
5. Return your file to the owner. Your answers are kept private; only aggregate results are published.
