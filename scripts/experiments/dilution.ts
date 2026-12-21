/**
 * Experiment 4: how does unrelated text added to a relevant document change its score?
 *
 *   npm run exp:dilution
 *
 * Appends 0, 1, 2, 4, ... unrelated sentences to one relevant document and measures its
 * cosine similarity to a fixed query, and the rank it would get if it replaced the
 * original in the corpus. Then pushes past the model's token limit to show truncation:
 * the same relevant text placed before or after a long block of filler.
 */
import { buildIndex } from '../../src/document-index.ts';
import { embed } from '../../src/embed.ts';
import { MODEL } from '../../src/model.ts';
import { rankDocuments } from '../../src/retrieval.ts';
import { cosineSimilarity } from '../../src/vector.ts';
import { f4, readJson, table, writeReport } from './lib.ts';

interface DilutionInput {
  query: string;
  relevantDocumentId: string;
  appendCounts: number[];
  truncationRepeats: number;
  filler: string[];
}

const input = await readJson<DilutionInput>('data/experiments/dilution.json');
const index = await buildIndex();
const original = index.documents.find((d) => d.id === input.relevantDocumentId);
if (!original) throw new Error(`document ${input.relevantDocumentId} not found`);
const [queryVector] = (await embed([input.query], 'query')).vectors;
const others = index.documents.filter((d) => d.id !== original.id);

async function measure(label: string, text: string) {
  const { vectors, tokenCounts, truncated } = await embed([text], 'passage');
  const vector = vectors[0];
  const ranked = rankDocuments(queryVector, [...others, { id: original!.id, text, vector }], others.length + 1);
  return {
    label,
    tokens: tokenCounts[0],
    truncated: truncated[0],
    cosine: cosineSimilarity(queryVector, vector),
    rankInCorpus: ranked.findIndex((r) => r.id === original!.id) + 1,
    text,
  };
}

const dilution = [];
for (const count of input.appendCounts) {
  const text = [original.text, ...input.filler.slice(0, count)].join(' ');
  dilution.push({ appended: count, ...(await measure(`+${count} sentences`, text)) });
}

const longFiller = Array.from({ length: input.truncationRepeats }, () => input.filler.join(' ')).join(' ');
const truncation = [
  await measure('relevant text only', original.text),
  await measure('relevant text, then long filler', `${original.text} ${longFiller}`),
  await measure('long filler, then relevant text', `${longFiller} ${original.text}`),
  await measure('long filler only', longFiller),
];

const row = (r: (typeof truncation)[number]) => [r.label, r.tokens, r.truncated ? 'yes' : 'no', f4(r.cosine), `${r.rankInCorpus} / ${index.documents.length}`];

await writeReport({
  name: '04-dilution',
  title: 'Experiment 4: diluting a relevant document with unrelated text',
  researchQuestion: 'How does adding irrelevant information to a document affect its similarity to a query, and what happens beyond the model\'s input limit?',
  command: 'npm run exp:dilution',
  data: { query: input.query, documentId: original.id, dilution, truncation },
  markdown: [
    `**Query:** ${input.query}  `,
    `**Document:** \`${original.id}\`, with sentences appended from \`data/experiments/dilution.json\``,
    '',
    '## Appending unrelated sentences',
    '',
    table(['Variant', 'Tokens', 'Truncated', 'Cosine to query', 'Rank in corpus'], dilution.map(row)),
    '',
    `## Beyond the ${MODEL.maxTokens}-token limit`,
    '',
    table(['Variant', 'Tokens', 'Truncated', 'Cosine to query', 'Rank in corpus'], truncation.map(row)),
    '',
    `"Tokens" is the length before truncation; the model only sees the first ${MODEL.maxTokens}. Rank is out of the ${index.documents.length} corpus documents, with this variant standing in for the original.`,
  ],
});
