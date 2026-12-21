/**
 * Helper for Experiment 8, not meant to be run directly: measures one cold start in a
 * fresh process and prints the timings as JSON on stdout.
 */
const processStartToScript = performance.now();

const importStart = performance.now();
const { embed, loadModel } = await import('../../src/embed.ts');
const importMs = performance.now() - importStart;

const { loadMs } = await loadModel();
const first = await embed(['How does a circuit breaker protect a system?'], 'query');

console.log(JSON.stringify({ processStartToScript, importMs, loadMs, firstInferenceMs: first.inferenceMs }));
