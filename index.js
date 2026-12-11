import { env } from 'cloudflare:workers';

const MODEL = '@cf/baai/bge-m3';
const TEMPERATURE = 0.1;

const isString = (value) => typeof value === 'string' || value instanceof String;

function text(value) {
  try{
    if(value instanceof Uint8Array){
      return new TextDecoder().decode(value);
    }
    return isString(value) ? String(value) : String(JSON.stringify(value));
  }catch{
    return String(value);
  }
}

function options(question) {
  if (question.type === 'noul') {
    return Object.entries({
      true: question.criteria?.true ?? 'Yes, the proposition is true.',
      false: question.criteria?.false ?? 'No, the proposition is false.',
    });
  }
  return Object.entries(question.criteria);
}

function cosine(a, b) {
  const dot = a.reduce((sum, value, i) => sum + value * b[i], 0);
  const norm = Math.hypot(...a) * Math.hypot(...b);
  return norm ? dot / norm : 0;
}

function distribution(scores) {
  const maximum = Math.max(...scores);
  const weights = scores.map((score) => Math.exp((score - maximum) / TEMPERATURE));
  const total = weights.reduce((sum, weight) => sum + weight, 0);
  return weights.map((weight) => weight / total);
}

function answer(question, entries, probabilities) {
  if (question.type === 'noul') {
    return { type: 'noul', noul: probabilities[0] };
  }
  const entropy = -probabilities.reduce((sum, p) => sum + p * Math.log(p), 0);
  const common = {
    type: question.type,
    probabilities: Object.fromEntries(entries.map(([key], i) => [key, probabilities[i]])),
    confidence: 1 - entropy / Math.log(entries.length),
  };
  if (question.type === 'score') {
    return {
      ...common,
      score: probabilities.reduce((sum, p, i) => sum + p * i, 0),
      legend: Object.fromEntries(entries),
    };
  }
  const winner = probabilities.indexOf(Math.max(...probabilities));
  return { ...common, choice: entries[winner][0] };
}

export async function classify(input) {
  const questions = Object.entries(input.questions);
  const entries = questions.map(([, question]) => options(question));
  const texts = [text(input.state)];
  const offsets = questions.map(([, question], i) => {
    const offset = texts.length;
    for (const [key, description] of entries[i]) {
      texts.push(`${text(question.instructions)}\n${key}: ${text(description ?? key)}`);
    }
    return offset;
  });

  const embeddings = [];
  let inputTokens = 0;
  // Small sequential batches avoid a single large inference request or a burst of calls.
  const texts_length = texts.length;
  for (let i = 0; i < texts_length; i += 32) {
    const result = await env.AI.run(MODEL, { text: texts.slice(i, i + 32) });
    embeddings.push(...result.data);
    inputTokens += result.usage?.input_tokens ?? result.usage?.prompt_tokens ?? 0;
  }

  return {
    model: MODEL,
    answers: Object.fromEntries(questions.map(([id, question], i) => {
      const scores = entries[i].map((_, j) => cosine(embeddings[0], embeddings[offsets[i] + j]));
      return [id, answer(question, entries[i], distribution(scores))];
    })),
    usage: { input_tokens: inputTokens, output_tokens: 0 },
  };
}

export default {
  async fetch(request) {
    if (request.method !== 'POST') {
      return new Response('Use POST with a Clef-shaped JSON body.', {
        status: 405,
        headers: { Allow: 'POST' },
      });
    }
    const input = await request.json();
    if (input.images?.length) {
      return Response.json({ error: 'BGE-M3 supports text and JSON state, not images.' }, { status: 415 });
    }
    return Response.json(await classify(input));
  },
};
