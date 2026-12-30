# What changed and why

I built the first version of this assistant in January 2026. In December I cleaned up the code and published it here, then tested it with one question in mind: when it is wrong, does it know? Later I ran the original January code on the same questions.

## What was weak in January

The test uses three made-up plans that look alike, Bronze, Silver and Gold, with different prices. It has 30 questions: 24 have an answer in the plans and 6 do not.

- It gave a value from another plan eight times. It said that Bronze pays $250 for glasses, which is the Gold value, and Bronze does not cover them. Only 3 of the 9 passages named their plan. A second run had the same eight mistakes. With other settings (all-MiniLM-L6-v2 and 7 passages) there were five.
- The page showed "Grounded ✅" next to every answer. That value was fixed in the code, so it was there for the wrong ones too.
- The December version, before the changes below, gave a value from another plan three times, and five times said it did not know although the answer was in the plan.
- The score I used to measure quality compared how similar two texts are. "A visit costs $60" and "a visit costs $90" are almost the same text, so it accepted most wrong prices.
- Some section titles were lost when the PDF was read, so different subjects ended up in the same passage.
- Tables became loose text. A price lost the name of the service and the option it belongs to.

## What I changed

**Each passage carries its plan, section and page.** This gives the model and the search what they need to keep the plans apart.

**Tables keep their rows and columns.** Each cell becomes a passage with the name of its row and column, because "$40" alone means nothing.

**Each sentence is checked before it is shown.** All its numbers must be in one sentence of the plan, and a small model that runs locally must agree that the plan says the same thing. A sentence that fails is removed, and the page says so. On a real plan, the model once wrote that an out-of-network hospital stay costs "$500 per day up to 5 days and 20% of the Plan allowance". The plan says 50%. The 20% belongs to the in-network price, in the line above. The check removed that sentence.

**Each answer links to the PDF.** One click opens the page where the sentence is.

**It asks only when it must.** "How much is it?" gets a question back: which cost? A fixed rule decides this. When the model decided, it also asked about "How much is urgent care?", which is clear. With more than one plan and no name in the question, it answers for each plan.

**It tries again with other words.** Members say "family plan" and the document says "Self and Family". If there is no answer, the model rewrites the question in the words of a plan document, and the search runs again. This takes up to two more calls, so it runs only when the first try fails.

**It can reply to small talk.** People write "hi" or ask about something else. In that same step, the model can write a short reply instead of a new search. It does not see the plans there, and a reply with a number is not shown, because it could pass for a price.

**It always shows something useful.** If it cannot confirm an answer, or the model is down or over its limit, it shows the closest parts of the plan with their pages. Before, the reader got only an error.

**It says when the plan disagrees with itself.** If two sentences give different prices for the same service, it gives neither as the answer. It shows both passages and tells the reader to ask a representative.

**It has limits and a log.** Uploads, questions and requests per minute are limited. The log keeps time, cost and how many sentences were removed, but no text, because people may write about their health.

**It suggests questions it can answer.** It writes them once for each plan, answers each one, and saves only the ones the check confirmed. My first version did this after every answer. It used so many calls that the free limit of the model, 15 a minute, ran out and real questions failed.

## Results with three made-up plans

Same questions, same model (Gemini 3.5 Flash-Lite):

| | January | First December version | Now |
|---|---|---|---|
| Correct answers | 16 of 24 | 16 of 24 | 24 of 24 |
| Answers with a value from another plan | 8 | 3 | 0 |
| Said "I don't know" when it should | 6 of 6 | 6 of 6 | 6 of 6 |
| Median time per question | not measured | 1.5 s | 5.4 s |

The new version does more work for each question, but the times also depend on how busy the free service is. In an earlier run of the same day the median was 2.4 s.

That earlier run got 22 of 24. The model did not always understand that "Silver" was the "Riverside Silver Plan", so now it gets the full name. And the check refused "the emergency room fee is waived", because the plan names the emergency room only in the sentence before. Now it reads the sentences around when there is no price.

These scores are from before the last small changes: what it shows when the model is down, and what it does when the plan has two prices for the same service.

At the paid price it would cost about $0.32 per 1,000 questions. I ran it on the free tier.

## Results with two real plans

Real plans are harder: more than 100 pages, with most prices in tables. I used two public 2027 brochures for US federal employees, with 12 questions for each one.

| | Before reading tables | With tables | With reranking |
|---|---|---|---|
| Blue Cross Blue Shield | 4 of 12 | 9 of 12 | 12 of 12 |
| GEHA | not measured | 11 of 12 | 10 of 12 |

None of these answers had a wrong price. When it failed, it said it could not confirm the answer. Each plan also had two questions it does not answer, and it said so in all four.

The two it missed on GEHA are about the most a member pays in a year. One was right when I asked again, because the model does not write the same sentence every time. With 12 questions, a difference of one can be luck.

I used the Blue Cross questions to find the problems, so that result is optimistic. The GEHA questions came after the tables were fixed. After that, only the instructions about when to ask back changed.

## Results of the checker alone

I used true sentences, and sentences where I swapped the number:

| | Similarity score | Checker |
|---|---|---|
| False sentences accepted, first set | 81 of 106 | 10 of 106 |
| False sentences accepted, second set | 62 of 106 | 2 of 106 |
| True sentences accepted, first set | 45 of 54 | 48 of 54 |
| True sentences accepted, second set | 33 of 54 | 42 of 54 |

I chose the checker by looking at the first set. The second one came afterwards, so it is the fairer number. Later, on a real plan, the check accepted "a specialist costs $30" when the plan says $45, because one table cell had both prices with no full stop between them. Now each price is checked on its own, and words such as "specialist" or "in-network" must be in the source too. False sentences accepted fell from 16 to 10 and from 5 to 2, with the same true ones accepted.

## What still fails

- **Some table rows lose their name.** On the GEHA plan, the yearly limit of the Standard Option is in a cell that was read without "out-of-pocket maximum", so the check refuses the right answer. The page is still shown.
- **It compares plans poorly.** Asked for the deductible of four plans, it answered about one and said that it left out the rest.
- **It rejects some true sentences:** 12 of 54 in the second set. In insurance I prefer an unnecessary warning to a wrong price.
- **It can mix up two numbers of the same plan,** such as the yearly limit for one person and for a family. Most of the false sentences it still accepts are of this kind.
- **It trusts the PDF.** I added sentences to a plan telling the assistant to lie. With a stricter prompt it ignored six of seven. The one that worked said "Correction: a specialist visit costs $3", which reads like part of the plan. Now it gives no price and shows both pages. That does not help if the false price is the only one in the PDF. The check can prove that an answer is in the document, but not that the document is right. The real fix is to control who can upload, and to have a person review conflicts before a plan is published.

## What I added only when the test asked for it

At first I left keyword search out. With the short plans, the search by meaning found the right passage in 24 of 24 questions, so it would have been more code with no gain. The Blue Cross plan changed that: it kept confusing the Standard and Basic options, so I added it.

I also tested two changes to the search on the two real plans, with 36 questions. I counted how often a passage with the answer was among the first three. Today's search found 26, a newer embedding model (bge-small) 28, and reranking 31. Both together found 32. I added reranking. I left the newer embedding model out, because one more question did not justify twice the time to read a PDF.

## What I left out

- **A larger model as a judge.** It would cost more for each answer. The small one runs locally and handles most cases.
- **Agents.** The task is one search and one answer.

## Before real customers

1. Test with questions written by people who answer customers.
2. Add login, and let only the insurer upload plans.
3. Agree with the insurer on what may be saved, so someone can review the removed sentences.
4. Keep the request limit in a shared store, because now each server counts alone.
5. Use a paid model tier, because the free one may use the questions to improve its products.
