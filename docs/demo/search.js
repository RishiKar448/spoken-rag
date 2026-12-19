// The same hybrid search as src/spokenrag/index.py, so the demo runs in the browser with no server.
// tests/parity.mjs checks that both versions rank passages identically.
const STOPWORDS = new Set(("a an and are as at be but by can did do does for from had has have how i if in into is it " +
  "its me my of on or our she so than that the their them then there these they this to was we were what when where " +
  "which who why will with would you your he his her about").split(" "));
export const QUERY_PREFIX = "Represent this sentence for searching relevant passages: ";

export function tokenize(text) {
  return (text.toLowerCase().match(/[a-z0-9_]+/g) || []).filter(w => !STOPWORDS.has(w))
    .map(w => w.length > 3 && w.endsWith("s") && !w.endsWith("ss") ? w.slice(0, -1) : w);
}

export class BM25 {
  constructor(docs, k1 = 1.2, b = 0.75) {
    this.k1 = k1; this.b = b;
    this.len = docs.map(d => d.length);
    this.avg = this.len.reduce((a, x) => a + x, 0) / Math.max(docs.length, 1) || 1;
    const df = new Map();
    this.tf = docs.map(d => {
      const m = new Map();
      for (const w of d) m.set(w, (m.get(w) || 0) + 1);
      for (const w of m.keys()) df.set(w, (df.get(w) || 0) + 1);
      return m;
    });
    this.idf = new Map([...df].map(([w, n]) => [w, Math.log(1 + (docs.length - n + 0.5) / (n + 0.5))]));
  }
  scores(query) {
    const words = [...new Set(query)];
    return this.tf.map((tf, i) => {
      const norm = this.k1 * (1 - this.b + this.b * this.len[i] / this.avg);
      return words.reduce((s, w) => tf.has(w) ? s + this.idf.get(w) * tf.get(w) * (this.k1 + 1) / (tf.get(w) + norm) : s, 0);
    });
  }
}

const top = (scores, depth) => scores.map((s, i) => i).sort((a, b) => scores[b] - scores[a] || a - b).slice(0, depth);

export function rrf(rankings, k = 60) {
  const score = new Map();
  for (const r of rankings) r.forEach((i, n) => score.set(i, (score.get(i) || 0) + 1 / (k + n + 1)));
  return [...score.keys()].sort((a, b) => score.get(b) - score.get(a) || a - b);
}

export class Index {
  constructor(data) {
    this.passages = data.passages;
    this.bm25 = new BM25(data.passages.map(p => tokenize(p.text + (p.slide ? "\n" + p.slide : ""))));
    const bytes = Uint8Array.from(atob(data.vectors), c => c.charCodeAt(0));  // int8, scaled by 127
    this.vectors = new Int8Array(bytes.buffer); this.dim = data.dim;
  }
  // queryVector is null until the embedding model has loaded; search is then keyword-only.
  search(query, queryVector, k = 5, depth = 50) {
    const s = this.bm25.scores(tokenize(query));
    const rankings = [top(s, depth).filter(i => s[i] > 0)];
    if (queryVector) {
      const d = this.passages.map((_, i) => {
        let x = 0;
        for (let j = 0; j < this.dim; j++) x += this.vectors[i * this.dim + j] * queryVector[j];
        return x;
      });
      rankings.push(top(d, depth));
    }
    return (rankings.length > 1 ? rrf(rankings) : rankings[0]).slice(0, k);
  }
  // The sentence inside a passage that shares the most rare words with the query: where the clip starts.
  bestSentence(query, p) {
    const q = new Set(tokenize(query));
    let best = 0, bestScore = -1;
    p.sentences.forEach((s, i) => {
      const score = [...new Set(tokenize(s.text))].reduce((a, w) => q.has(w) ? a + (this.bm25.idf.get(w) || 0) : a, 0);
      if (score > bestScore) { best = i; bestScore = score; }
    });
    return best;
  }
}
