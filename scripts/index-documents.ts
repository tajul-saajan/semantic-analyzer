/**
 * Indexing-time path: embed data/documents.json into .cache/embeddings.json.
 *
 *   npm run index
 *
 * Run it twice to see the cache work: the second run embeds nothing.
 * Edit one document and run again: only that document is re-embedded.
 */
import { buildIndex, CACHE_PATH } from '../src/document-index.ts';
import { MODEL } from '../src/model.ts';

const start = performance.now();
const index = await buildIndex();
const totalMs = performance.now() - start;

console.log(`
Model:           ${MODEL.id} @ ${MODEL.revision.slice(0, 10)}
Documents:       ${index.documents.length}
Cache hits:      ${index.cacheHits}
Cache misses:    ${index.cacheMisses} (embedded now)
Embedding time:  ${index.embeddingMs.toFixed(1)} ms
Total time:      ${totalMs.toFixed(1)} ms (includes model load when anything was embedded)
Cache file:      ${CACHE_PATH}
`);
