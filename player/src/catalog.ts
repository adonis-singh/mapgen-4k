// SPDX-License-Identifier: MPL-2.0
import type {Song} from './types.ts'

// A bundled revision supersedes exact local exports. Keep the old pack
// and its scores in IndexedDB under the original ID.
export function mergeLibrary(builtins:Song[], imports:Song[]):Song[]{
  const catalog=new Map<string,Song>()
  for(const entry of builtins){
    catalog.set(entry.id,entry)
    for(const id of entry.replaces??[])catalog.set(id,entry)
  }
  const visible=new Map<string,Song>()
  for(const local of imports){
    const shared=catalog.get(local.id)
    const item=shared?{...shared,added:local.added}:local
    if(!visible.has(item.id)||visible.get(item.id)!.added<item.added)visible.set(item.id,item)
  }
  for(const item of builtins)if(!visible.has(item.id))visible.set(item.id,item)
  return [...visible.values()]
}
