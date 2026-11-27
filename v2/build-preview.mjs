import {readFile,writeFile} from 'node:fs/promises';
const base=new URL('./',import.meta.url),read=name=>readFile(new URL(name,base),'utf8');
const [html,css,core,app,data]=await Promise.all(['index.html','styles.css','core.mjs','app.js','assets/original-lessons.json'].map(read));
let code=core.replaceAll('export ','')+'\n'+app.replace(/^import .*?;\n/,'').replace('let original={};','let original='+data+';');
code=code.slice(0,code.indexOf("try{const response=await fetch('assets/original-lessons.json')"));
const out=html.replace('<link rel="stylesheet" href="styles.css">',()=>'<style>'+css+'</style>').replace('<script type="module" src="app.js"></script>',()=>'<script>'+code.replaceAll('</script','<\\/script')+'</script>');
await writeFile(new URL('preview.html',base),out);
console.log('Created v2/preview.html: offline HTML with embedded logic and reading, using local assets.');
