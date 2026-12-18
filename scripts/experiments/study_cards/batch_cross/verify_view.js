const fs=require("node:fs"), vm=require("node:vm"), assert=require("node:assert/strict")
const file=process.argv[2]
const source=fs.readFileSync(file,'utf8').split('<script>')[1].split('</script>')[0]
const elements={}
function make(){return {children:[],style:{},value:'',append(...nodes){this.children.push(...nodes)},replaceChildren(){this.children=[]}}}
const document={createElement:make,getElementById(id){return elements[id]??=make()}}
document.getElementById('filter').value='all'
vm.runInNewContext(source,{document})
for (const [kind,total] of Object.entries({all:140,gain:7,loss:8,cross:4,flip:2,keep:12,parent:19,tuned:15,seen:5,pic:54})){
    elements.filter.value=kind
    elements.filter.onchange()
    assert.equal(elements.stat.textContent,'1 / '+total)
    for(let i=1;i<=total;i++){
        assert.equal(elements.body.children[1].children.length,4)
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
