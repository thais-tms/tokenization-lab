import assert from 'node:assert/strict';
import {wordTokens,compare,subwordTokens,nextMerge,wordpiece,unigramPaths,numberGroups} from '../core.mjs';
const ana=wordTokens('Ana lê livros e Ana escreve histórias!');
assert.equal(ana.length,8);assert.equal(new Set(ana).size,7);
assert.deepEqual(subwordTokens('reorganização'),['re','organiza','ção']);
assert.deepEqual(subwordTokens('reorganization','en-US'),['re','organiz','ation']);
const symbol='é 👩🏽‍💻';assert.equal(compare(symbol).small.join(''),symbol);
assert.equal(compare('é',true).small.length,2);assert.equal(compare('e\u0301',true).small.length,3);
assert.deepEqual(compare('').word,[]);assert.deepEqual(compare('').small,[]);assert.deepEqual(compare('').subword,[]);
assert.equal(wordTokens('<script>alert(1)</script>').join(''),'<script>alert(1)</script>');
const initial=['low','low','lower'].map(w=>Array.from(w)),merge=nextMerge(initial);
assert.deepEqual(merge.pair,['l','o']);assert.equal(merge.count,3);assert.deepEqual(merge.words[0],['lo','w']);assert.equal(initial[0].join(''),'low');assert.equal(nextMerge([]),null);
assert.deepEqual(wordpiece('playing',['play','##ing']),['play','##ing']);
assert.deepEqual(wordpiece('playful',['play']),['[UNK]']);assert.deepEqual(wordpiece('playful',['play','##ful']),['play','##ful']);
assert.deepEqual(wordpiece('playful',['p','##lay','##ful']),['p','##lay','##ful']);
for(const weight of [2,30]){let lex={ban:8,ana:6,ba:7,nana:weight},sum=Object.values(lex).reduce((a,b)=>a+b,0);lex=Object.fromEntries(Object.entries(lex).map(([p,w])=>[p,w/sum]));let paths=unigramPaths('banana',lex);assert.equal(paths.length,2);assert.equal(paths[0].parts.join(''),'banana');assert.deepEqual(paths[0].parts,weight===2?['ban','ana']:['ba','nana']);}
for(const right of [false,true])assert.equal(numberGroups('1234567',3,right).join(''),'1234567');
assert.deepEqual(numberGroups('1234567',3,true),['1','234','567']);assert.deepEqual(numberGroups('91234567',3,true),['91','234','567']);
console.log('PASS: bilingual example counts, Unicode/bytes, illustrative subwords, BPE merge counts, WordPiece coverage, Unigram probabilities, and number alignment.');
