local diagram_number = 0

function CodeBlock(block)
  if not block.classes:includes("mermaid") or not FORMAT:match("latex") then
    return nil
  end

  diagram_number = diagram_number + 1
  local source = string.format(".build/mermaid-%d.mmd", diagram_number)
  local image = string.format(".build/mermaid-%d.pdf", diagram_number)
  local source_file = assert(io.open(source, "w"))
  source_file:write(block.text)
  source_file:close()

  pandoc.pipe(
    "npx",
    {
      "--yes",
      "@mermaid-js/mermaid-cli",
      "--input", source,
      "--output", image,
      "--backgroundColor", "transparent",
      "--puppeteerConfigFile", "puppeteer.json",
    },
    ""
  )

  return pandoc.RawBlock(
    "latex",
    "\\begin{center}\n"
      .. "\\includegraphics[width=0.92\\linewidth,height=0.70\\textheight,keepaspectratio]{"
      .. image
      .. "}\n\\end{center}"
  )
end
