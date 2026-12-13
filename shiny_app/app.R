library(shiny)
library(sf)
sf_use_s2(FALSE)
geo <- st_read('data/regions.geojson',quiet=TRUE)
reg <- read.csv('../results/tables/regional_analysis.csv')
workers <- read.csv('../results/diagnostics/tables/test_workers.csv',check.names=FALSE)
labels <- c('Northeast','Midwest','South','West')
source('explorer.R',local=TRUE)

ui <- fluidPage(
  titlePanel('Work hours and prediction errors across U.S. regions'),
  p('Select or click a region to compare its average work hours with the model\'s individual predictions.'),
  fluidRow(column(3,
    radioButtons('metric','Map color',choices=c('Weighted mean hours'='hours','Original linear-model bias'='bias')),
    selectInput('region','Selected region',choices=setNames(1:4,labels),selected='1'),
    textOutput('details'),br(),
    p('Map shows broad interview regions, not state estimates. Lower 48 states shown; regional estimates use all complete-case workers in the analytic sample.'),
    p('Map bias = original model predicted minus observed hours. Regional mean intervals use survey design; bias intervals use fixed-model test-worker bootstraps.')),
    column(9,plotOutput('map',height='370px',click='map_click'))),
  explorer_ui
)
server <- function(input,output,session) {
  selected_region <- reactive(as.integer(input$region))
  selected_workers <- reactive(workers[workers$region==selected_region(),])
  observeEvent(input$map_click,{
    pt <- st_sfc(st_point(c(input$map_click$x,input$map_click$y)),crs=4326)
    hit <- which(lengths(st_intersects(geo,pt))>0)
    if(length(hit)) updateSelectInput(session,'region',selected=as.character(geo$region[hit[1]]))
  })
  output$map <- renderPlot({
    values <- if(input$metric=='hours') reg$weighted_mean_hours else reg$test_bias
    limits <- if(input$metric=='hours') c(38,44) else c(-5,5)
    palette <- if(input$metric=='hours') colorRampPalette(c('#eff3ff','#08306b'))(100) else
      colorRampPalette(c('#2166ac','#f7f7f7','#b2182b'))(100)
    bins <- pmax(1,pmin(100,round((values-limits[1])/diff(limits)*99)+1))
    colors <- palette[bins[match(geo$region,reg$region)]]
    plot(st_geometry(geo),col=colors,border='white',lwd=2,axes=TRUE,
         main=if(input$metric=='hours') 'Weighted average hours last week' else 'Mean linear-model prediction bias (hours)')
    plot(st_geometry(geo[geo$region==selected_region(),]),add=TRUE,border='#e67e22',lwd=3)
    legend('bottomleft',legend=paste(labels,sprintf('%.1f hours',values)),fill=palette[bins],bty='n',cex=.9)
  })
  output$details <- renderText({
    g <- reg[reg$region==selected_region(),]
    sprintf('%s: n=%d (test n=%d). Weighted mean %.1f hours [95%% CI %.1f, %.1f]. Test bias %+.1f hours [%.1f, %.1f].',
      g$label,g$n,g$test_n,g$weighted_mean_hours,g$CI_low,g$CI_high,g$test_bias,g$bias_low,g$bias_high)
  })
  explorer <- explorer_server(input,output,session,selected_workers,selected_region)

}
shinyApp(ui,server)
