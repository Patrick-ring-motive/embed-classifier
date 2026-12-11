# Embed classifier

Cloudflare Worker using the Workers AI binding and `@cf/baai/bge-m3` to return Clef-shaped decisions for text and JSON state. No runtime dependencies or API keys.

## Run

Requires Node.js 22.15+ and a Cloudflare account with Workers AI access.

```sh
npm install
npx wrangler login
npm run dev
```

Workers AI inference runs remotely, even during local development, and may incur charges. The Worker imports `env` from `cloudflare:workers` and accesses `env.AI` during classification. Tests use a Node.js module hook to mock that import and do not send data to Cloudflare.

```sh
npm test
npm run build
npm run deploy
```

The deployed endpoint has no authentication. Anyone who can reach it can consume your Workers AI quota. Decide how to restrict exposure before deploying publicly.

## API

POST a Clef request body to the Worker URL (any path). Responses are the raw model-shaped result, not the Cloudflare REST API's `result`/`success` envelope.

```sh
curl http://localhost:8787/ \
  -H 'Content-Type: application/json' \
  -d '{
    "model": "clef",
    "state": "Checkout has been unavailable for the last hour.",
    "questions": {
      "urgent": {
        "type": "noul",
        "instructions": "Is this request urgent?",
        "criteria": {
          "true": "An outage needing immediate attention",
          "false": "A routine question that can wait"
        }
      },
      "team": {
        "type": "choice",
        "instructions": "Which team should handle this request?",
        "criteria": {
          "billing": "Invoices and refunds",
          "technical": "Outages and software errors",
          "sales": "Plans and upgrades"
        }
      },
      "severity": {
        "type": "score",
        "instructions": "How severe is the impact?",
        "criteria": ["No impact", "Minor inconvenience", "Service unavailable"]
      }
    }
  }'
```

Supported question and answer shapes:

- `noul`: optional `criteria.true` / `criteria.false`; answer `{ "type": "noul", "noul": <yes probability> }`.
- `choice`: option-description map; answer includes `type`, `choice`, `probabilities`, `confidence`.
- `score`: ordered description array; answer includes `type`, `score`, `legend`, `probabilities`, `confidence`. Score is the probability-weighted, zero-based level index.

Strings are embedded directly; structured state, instructions, and descriptions are JSON-serialized. Null choice descriptions use the option ID. Ties select the first option. Valid Clef text requests are expected; this wrapper does not reproduce Clef input validation or error responses.

## Compatibility and limitations

**This is shape compatibility for text decisions, not Clef model equivalence.** BGE-M3 is an embedding model, not an instruction-following or multimodal decision model.

- Each candidate embeds the question instructions, option ID, and description. State is embedded separately. Cosine similarities become a softmax distribution at fixed temperature `0.1`.
- `confidence` is `1 - normalized entropy`. Cloudflare does not document Clef's exact confidence formula; this is a local heuristic, not a reproduction of it.
- Probabilities are uncalibrated similarity weights, not verified likelihoods. Negation, reasoning, numerical rules, and bare yes/no questions can perform poorly. Prefer explicit positive and negative descriptions; evaluate against labeled data before using thresholds.
- `model` accepts the Clef selector for client compatibility but does not select a backend. Response `model` truthfully reports `@cf/baai/bge-m3`.
- Images return HTTP 415; video, audio, and Clef's context-window/truncation behavior are not supported. Provide text descriptions upstream if needed.
- `usage.output_tokens` is zero: embeddings do not generate tokens. `usage.input_tokens` sums upstream `input_tokens` or `prompt_tokens` when supplied; otherwise zero means **unavailable**, not free inference. Do not use it for billing.
- Embeddings run in sequential batches of 32. Model input limits still apply; large schemas incur multiple calls. No cross-request cache or state is stored.
- Uses the documented Workers binding `{ text: [...] }` example and `{ data: number[][] }` embedding result. The current BGE-M3 raw schema instead describes `contexts`/`request_id`; those documents are inconsistent. Mock tests and dry-run builds cannot establish live inference compatibility. Verify a real request in your account before production use.

## References

- [BGE-M3](https://developers.cloudflare.com/workers-ai/models/bge-m3/)
- [Clef API](https://developers.cloudflare.com/workers-ai/models/clef/)
- [Decision models](https://developers.cloudflare.com/workers-ai/concepts/decision-models/)
