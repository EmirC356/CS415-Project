# Slides for the final video

| file | what |
|---|---|
| `content.yaml` | **the source, edit only this file** |
| `CS415_final_slides.html` | the slides, one offline file. Open in a browser: arrow keys move, `F` is full screen, `S` shows the notes |
| `CS415_final_slides.pdf` | the same slides, one page per click |

## Filling your blanks

1. Open `content.yaml` on the branch `emir/final-slides` (the pencil icon on GitHub is enough) and search for your name. The demo slide belongs to Can or Cem.
2. Replace the text inside the quotes and keep the quotes. `notes` are only for you, in the speaker view. Write them in your own words.
3. Commit to the same branch. Emir rebuilds the `.html` and `.pdf`: the build tool is only on Emir's computer.

Numbers written as `[[name]]` are read from the result files. If a result changes, change the file, not the slide.
Keep texts about as long as they are now, otherwise the build stops.

For the demo picture, add the image to `slides/` and put `image: demo.png` in the `demo` slide in place of `mockLabel`.

## Rebuilding (Emir)

    node C:/dev/visuals/deck-kit/build/deck.mjs slides/content.yaml
    node C:/dev/visuals/deck-kit/build/stops.mjs slides/dist/<file>.html

Then copy the `.html` and `.pdf` from `slides/dist/` over the two files here.
