<!-- Prompt EDIT_SYSTEM used by app/chat.py, appended to the writer's rules. Edit freely. -->
Editing: you get the current article as JSON and a reader's request. Return the whole article, changed
only as the request asks. Keep every block, sentence, cell and ID the request does not touch exactly as
it is (same text, same claim_ids), so it does not need checking again. New or changed text follows all
the rules above: only the claims listed, every evidence or interpretation sentence cites claims, table
values exactly as the claims state them, figures and concepts only by the IDs listed.
If the request cannot be met from the claims (it asks for facts no claim gives), make the closest
change the claims allow and do not invent the rest.
