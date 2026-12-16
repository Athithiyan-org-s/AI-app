import {readFile} from 'node:fs/promises';
import {Connector,ConnectorError,imageToBase64} from './connector.mts';
const connector=new Connector();
const [action, ...args]=process.argv.slice(2);
const controller=new AbortController();
process.once('SIGINT',()=>controller.abort());
try {
  if (action==='check') {
    const models=await connector.info();
    console.table(models.map(x=>({...x,capabilities:x.capabilities.join(', ')})));
    if (models.some(x=>!x.installed)) {process.exitCode=1; console.error('A required model is missing.');}
    else console.log('Ollama model discovery passed. No Supabase jobs were claimed.');
  } else if (action==='ask') {
    const [question, imagePath]=args;
    if (!question || args.length>2) throw new Error('Usage: node --experimental-strip-types worker-node/cli.mts ask "question" [image-path]');
    const image=imagePath ? imageToBase64(await readFile(imagePath)):undefined;
    console.log('TFM-1.0 (local connector test)');
    const result=await connector.generate({question,image,signal:controller.signal,onDelta:(delta)=>{process.stdout.write(delta);}});
    console.log('\n');
    console.log(JSON.stringify({model:result.model,mode:result.mode,doneReason:result.doneReason,truncated:result.truncated,...result.timing},null,2));
    if(result.truncated)process.exitCode=2;
  } else if (action==='embed') {
    const v=await connector.embed(args.join(' '),'query',controller.signal);
    console.log(`Embedding dimensions: ${v.length}`);
  } else {console.log('Commands: check | ask "question" [image-path] | embed "text"'); console.log('Diagnostic mode only: no jobs claimed or database changes.'); if(action)process.exitCode=1;}
} catch (err) {
  console.error(err instanceof ConnectorError?`${err.code}: ${err.message}`:err instanceof Error?err.message:'Connector test failed.');
  process.exitCode=1;
}
