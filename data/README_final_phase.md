# Final phase: test.jsonl

`test.jsonl` has 4,000 requests (fields: id, request, tools), with the answers hidden. The tools are the same as in
`tools.json`.

Make one prediction for every id (test-00001 to test-04000) in the same format as the development phase: a single
`predictions.json` object keyed by request id. Zip it and submit it under My Submissions in the Final phase.

The final ranking uses exact-match accuracy on this test set. You can submit up to 2 times a day (5 in total).
