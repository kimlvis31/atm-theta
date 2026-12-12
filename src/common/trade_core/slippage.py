from common.constants import (
    DEPTHBINS, DEPTHINDEX_SOURCE,
    DEPTHINDEX_ASKS0, DEPTHINDEX_ASKS1, DEPTHINDEX_ASKS2, DEPTHINDEX_ASKS3, DEPTHINDEX_ASKS4, DEPTHINDEX_ASKS5,
    DEPTHINDEX_BIDS0, DEPTHINDEX_BIDS1, DEPTHINDEX_BIDS2, DEPTHINDEX_BIDS3, DEPTHINDEX_BIDS4, DEPTHINDEX_BIDS5,
    FORMATTEDDATATYPE_DUMMY, FORMATTEDDATATYPE_EMPTY,
)

GSP_INDICES = {'BUY':  [DEPTHINDEX_ASKS0, DEPTHINDEX_ASKS1, DEPTHINDEX_ASKS2, DEPTHINDEX_ASKS3, DEPTHINDEX_ASKS4, DEPTHINDEX_ASKS5],
               'SELL': [DEPTHINDEX_BIDS0, DEPTHINDEX_BIDS1, DEPTHINDEX_BIDS2, DEPTHINDEX_BIDS3, DEPTHINDEX_BIDS4, DEPTHINDEX_BIDS5]}
GSP_DEFAULTPENALTY      = {'BUY': 0.0500, 'SELL': -0.0500}
GSP_DEFAULTCOMPENSATION = {'BUY': 0.0001, 'SELL': -0.0001}
def getSlippedPrice(side, quantity, reference_price, depth, precision_price):
    #[1]: Depth Check
    if depth is None or depth[DEPTHINDEX_SOURCE] in (FORMATTEDDATATYPE_DUMMY, FORMATTEDDATATYPE_EMPTY):
        return round(reference_price * (1.0 + GSP_DEFAULTCOMPENSATION[side]), precision_price)

    #[2]: Computation Variables
    quantity_rem            = quantity
    total_executed_notional = 0.0

    #[3]: Computation Parameters
    default_penalty     = GSP_DEFAULTPENALTY[side]
    price_worst_reached = reference_price * (1.0 + default_penalty)

    #[4]: Depth Bins Iteration & Liquidity Consumption
    for idx in GSP_INDICES[side]:
        #[4-1]: Bin
        bin_notional = depth[idx]
        if bin_notional <= 0:
            continue
        binRange = DEPTHBINS[idx]
        if   side == 'BUY':  pct_start = binRange[0]; pct_end = binRange[1]
        elif side == 'SELL': pct_start = binRange[1]; pct_end = binRange[0]
        p_start = reference_price * (1.0 + (pct_start / 100.0))
        p_end   = reference_price * (1.0 + (pct_end   / 100.0))
        bin_avg_price = (p_start + p_end) / 2.0
        bin_max_qty   = bin_notional / bin_avg_price
        
        #[4-2]: Worst Price Reached
        price_worst_reached = p_end
        
        #[4-3]: Execution check
        #---[4-3-1]: The Remaining Order Is Fully Filled Within This Current Bin
        if quantity_rem <= bin_max_qty:
            ratio     = quantity_rem / bin_max_qty
            p_reached = p_start + ratio * (p_end - p_start)
            chunk_avg = (p_start + p_reached) / 2.0
            total_executed_notional += (quantity_rem * chunk_avg)
            quantity_rem = 0.0
            break
        #---[4-3-2]: The Entire Bin Is Exhausted
        else:
            total_executed_notional += bin_notional
            quantity_rem -= bin_max_qty
            
    #[5]: Fat Finger Penalty Handling
    if 0 < quantity_rem:
        total_executed_notional += (quantity_rem * price_worst_reached)
        
    #[6]: Return The Final Volume-Weighted Average Execution Price
    return round(total_executed_notional / quantity, precision_price)
