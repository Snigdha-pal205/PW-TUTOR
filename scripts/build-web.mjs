import {mkdir,cp,readFile,writeFile,rm} from 'node:fs/promises';
await rm('dist',{recursive:true,force:true});
await mkdir('dist',{recursive:true});
let html=await readFile('ui/index.html','utf8');
html=html.replace('</head>','<script src="/connection.js"></script></head>');
await writeFile('dist/index.html',html);
await cp('ui/assets','dist/assets',{recursive:true});
await cp('web/connection.js','dist/connection.js');
console.log('PW Tutor web build: dist/');
