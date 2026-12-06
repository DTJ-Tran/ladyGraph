# The invariant of the OKF-indexing layer

Think of the system as a library. The documents are the books, the chunks are numbered passages cut from them, and the new "concept index" is a smart subject catalogue. The admin's settings are the librarian's rules. The invariants are promises the catalogue must always keep.

## The setup in one sentence

We build the catalogue from the passages alone. The librarian's rules are applied at the moment someone asks a question, not baked into the catalogue.

## Invariant about the catalogue

1. **Every topic points to real text.** The catalogue can't list a topic unless at least one actual passage talks about it. Nothing is made up.
2. **Departments stay separate.** A topic in the HR section never points to a passage in the Credit section.
3. **Quotes are exact.** Whatever the catalogue says a passage contains, you can open the book and find those exact words on that page.
4. **Rebuilding gives the same result.** Build the catalogue twice from the same books and you get the same catalogue, not a slightly different one each time.
5. **Removed books leave no trace.** When a book is withdrawn or replaced, every topic and link that depended only on it disappears too. No dead links.
6. **Only published material counts.** Drafts never sneak into the catalogue.
7. **"This document amends that one" comes only from people.** That link is never guessed by the machine.

## Invariant about the librarian's rules

8. **Changing the rules doesn't mean re-cataloguing.** The librarian can edit the rules any time and the catalogue keeps working.
9. **The librarian's vocabulary wins.** If the glossary says the official name is X, the catalogue uses X, and the listed nicknames lead to it.
10. **The machine doesn't put words in your mouth.** Synonyms the machine learned are never quietly added to your search. Adding too much extra wording to searches hurt accuracy badly in a past test.
11. **Restrictions stay restrictions.** If the rules say "only search policy documents for this kind of question," the catalogue can't slip in results from elsewhere.

## Invariant about searching

12. **Turning it off changes nothing.** With the new feature switched off, search behaves exactly as it does today.
13. **It can only add, never take away.** The new catalogue can suggest extra passages but never hides ones the old search would have found.
14. **It doesn't wander off.** It follows at most a couple of "see also" links and never goes in circles.
15. **Every result can say why it's there.** Each answer comes from either a direct match or a trail you can show, like "you asked about X → X is defined in Article 5 → here is Article 5."

In short, the catalogue must be truthful, tidy and predictable, and the humans' settings always have the final say.