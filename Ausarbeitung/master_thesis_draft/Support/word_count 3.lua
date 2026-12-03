-- Main-text word-count estimate for LuaLaTeX.
-- Reimplements the supplied thesis template's feature without obsolete
-- ConTeXt character tables. Counts letter runs of >= threshold characters.
-- The TeX wrapper excludes writing prompts and limits counting to Chapters/.
packagedata = packagedata or {}
local wc = {threshold = 2, total = 0, unique = 0, known = {}}
packagedata.word_count = wc
local glyph = node.id('glyph')
local disc = node.id('disc')
local kern = node.id('kern')
local penalty = node.id('penalty')
local hlist = node.id('hlist')
local function insert(chars)
  if #chars >= wc.threshold then
    local word = table.concat(chars)
    wc.total = wc.total + 1
    if not wc.known[word] then
      wc.known[word] = true
      wc.unique = wc.unique + 1
    end
  end
end
function wc.callback(head)
  local chars = {}
  local function finish()
    insert(chars)
    chars = {}
  end
  for n in node.traverse(head) do
    if n.id == glyph then
      local lower = tex.getlccode(n.char)
      if lower and lower > 0 then
        chars[#chars + 1] = utf8.char(lower)
      else
        finish()
      end
    elseif n.id == disc or n.id == kern or n.id == penalty then
      -- Do not split a word at discretionary hyphenation or font kerning.
    elseif n.id == hlist and n.head then
      finish()
      wc.callback(n.head)
    else
      finish()
    end
  end
  finish()
  return head
end
function wc.set_threshold(n) wc.threshold = tonumber(n) or 2 end
function wc.dump_total_word_count()
  local f = assert(io.open('log_lua.txt', 'w'))
  f:write('MAIN-TEXT WORD-COUNT ESTIMATE\n')
  f:write('Scope: main chapters, including headings; drafting prompts excluded.\n')
  f:write('Front matter, references and appendices are excluded.\n')
  f:write(string.format('Minimum letters per word: %d\n', wc.threshold))
  f:write(string.format('Total number of words: %d\n', wc.total))
  f:write(string.format('Number of unique words: %d\n', wc.unique))
  f:write(string.format('Informational normalised pages at 300 words/page: %.2f\n', wc.total/300))
  f:write('This heuristic estimate is not a confirmed programme word limit.\n')
  f:close()
end
