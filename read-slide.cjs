const { createWorker } = require("tesseract.js");
const { resolve } = require("node:path");

async function readSlide() {
  const worker = await createWorker("eng", 1, {
    langPath: resolve(__dirname, "node_modules/@tesseract.js-data/eng/4.0.0_best_int"),
    cacheMethod: "none",
  });

  try {
    const { data } = await worker.recognize(process.argv[2], {}, { blocks: true });
    const lines = (data.blocks ?? []).flatMap(block => block.paragraphs.flatMap(paragraph =>
      paragraph.lines.map(line => ({
        text: line.text.trim(),
        box: line.bbox,
        words: line.words.map(word => ({ text: word.text.trim(), box: word.bbox })),
      }))
    ));
    process.stdout.write(JSON.stringify(lines));
  } finally {
    await worker.terminate();
  }
}

readSlide().catch(error => {
  console.error(error.message);
  process.exitCode = 1;
});
