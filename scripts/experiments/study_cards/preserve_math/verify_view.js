const fs=require("node:fs"), vm=require("node:vm"), assert=require("node:assert/strict")
const file=process.argv[2]
const source=fs.readFileSync(file,'utf8').split('<script>')[1].split('</script>')[0]
const elements={}
function make(){return {children:[],style:{},value:'',append(...nodes){this.children.push(...nodes)},replaceChildren(){this.children=[]}}}
const document={createElement:make,getElementById(id){return elements[id]??=make()}}
document.getElementById('filter').value='all'
vm.runInNewContext(source,{document})
const input=fs.readFileSync(process.argv[3],'utf8').trim().split(/\r?\n/).map(JSON.parse)
let totals={all:140,gain:0,loss:0,recover:0,fresh:0,hurt:0,both:0,near:8,pic:54}
for(let x of input){
const [a,b,c]=[x.parent.valid,x.repair.valid,x.preserve.valid]
totals.gain+=!b&&c;totals.loss+=b&&!c;totals.recover+=a&&!b&&c;totals.fresh+=!a&&c;totals.hurt+=a&&!c;totals.both+=!a&&b&&c
}
for (const [kind,total] of Object.entries(totals)){
    elements.filter.value=kind
    elements.filter.onchange()
    if(!total){assert.equal(elements.body.children.length,0);continue}
    assert.equal(elements.stat.textContent,'1 / '+total)
    for(let i=1;i<=total;i++){
        assert.equal(elements.body.children[1].children.length,3)
        assert.equal(elements.stat.textContent,i+' / '+total)
        elements.next.onclick()
    }
    elements.prev.onclick()
    assert.equal(elements.stat.textContent,total+' / '+total)
    console.log(kind,total)
}
elements.filter.value='all'
elements.search.value='3816'
elements.search.oninput()
assert.equal(elements.stat.textContent,'1 / 8')
elements.search.value='999999'
elements.search.oninput()
assert.equal(elements.body.children.length,0)
