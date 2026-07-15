"""
Fan Gear Order Support — MCP Server (Phase 1)

Exposes five tools over the Model Context Protocol:
  • get_order_status       — look up a single order by ID
  • get_order_history      — list all orders for a customer
  • check_return_eligibility — apply policy rules to decide if return is allowed
  • initiate_return        — mark an order as returned (mock; no payment logic)
  • search_policy          — semantic search over the returns & refunds policy doc

Run from fan-gear-agent/:
    python -m mcp_server.server

Test interactively with the MCP Inspector:
    mcp dev run_server.py
"""

import uuid
from datetime import date

from mcp.server.fastmcp import FastMCP

from mcp_server.database import get_order, get_orders_by_customer, set_order_status
from mcp_server.embeddings import get_searcher

mcp = FastMCP(
    "fan-gear-order-support",
    instructions=(
        "You are a customer support agent for Fan Gear Store. "
        "Use the provided tools to look up order information, check return eligibility, "
        "and answer policy questions. Always verify order details before taking any action. "
        "Never initiate a return without first confirming the customer's intent."
    ),
)

# ---------------------------------------------------------------------------
# Internal helpers (not exposed as MCP tools)
# ---------------------------------------------------------------------------

_RETURN_WINDOW_DAYS = 30


def _eligibility_check(order_id: str) -> dict:
    """Core eligibility logic shared by check and initiate tools."""
    order = get_order(order_id)
    if order is None:
        return {
            "eligible": False,
            "order_id": order_id,
            "reason": f"Order '{order_id}' was not found. Please verify the order ID.",
        }

    status = order["status"]

    if status == "returned":
        return {
            "eligible": False,
            "order_id": order_id,
            "status": status,
            "reason": "This order has already been returned and refunded.",
        }

    if status in ("processing", "shipped"):
        return {
            "eligible": False,
            "order_id": order_id,
            "status": status,
            "reason": (
                f"Order is currently '{status}' and has not been delivered yet. "
                "Returns are only available after delivery. If you need to cancel "
                "a processing order, contact support immediately."
            ),
        }

    if status != "delivered":
        return {
            "eligible": False,
            "order_id": order_id,
            "status": status,
            "reason": f"Unexpected order status '{status}'. Please contact support.",
        }

    # Final Sale is a permanent disqualifier — check before the date window
    # so the reason is always accurate regardless of order age.
    if order["final_sale"]:
        final_items = [i["name"] for i in order["items"] if i.get("final_sale")]
        return {
            "eligible": False,
            "order_id": order_id,
            "status": status,
            "reason": "This order contains Final Sale items, which are not eligible for return per our policy.",
            "final_sale_items": final_items,
        }

    order_date = date.fromisoformat(order["order_date"])
    days_since = (date.today() - order_date).days

    if days_since > _RETURN_WINDOW_DAYS:
        return {
            "eligible": False,
            "order_id": order_id,
            "status": status,
            "order_date": order["order_date"],
            "days_since_order": days_since,
            "reason": (
                f"The 30-day return window has expired. "
                f"This order was placed {days_since} days ago "
                f"(order date: {order['order_date']})."
            ),
        }

    days_remaining = _RETURN_WINDOW_DAYS - days_since
    return {
        "eligible": True,
        "order_id": order_id,
        "status": status,
        "order_date": order["order_date"],
        "days_since_order": days_since,
        "days_remaining_in_window": days_remaining,
        "reason": (
            f"Order is eligible for return. "
            f"You have {days_remaining} day(s) remaining in the return window."
        ),
    }


# ---------------------------------------------------------------------------
# MCP Tools
# ---------------------------------------------------------------------------


@mcp.tool()
def get_order_status(order_id: str) -> dict:
    """
    Retrieve the full details of a specific order by its order ID.

    Returns order metadata including: customer name, items ordered (with
    quantities and prices), current status (processing / shipped / delivered /
    returned), order date, tracking number, and order total.

    Use this tool whenever a customer asks about a specific order — tracking,
    what they ordered, delivery status, etc.

    Args:
        order_id: The order identifier, e.g. "ORD-1001". Must match exactly.

    Returns:
        Full order record as a dict, or an error dict if not found.
    """
    order = get_order(order_id)
    if order is None:
        return {
            "error": True,
            "message": f"Order '{order_id}' not found. Please ask the customer to double-check their order ID.",
        }
    return order


@mcp.tool()
def get_order_history(customer_id: str) -> dict:
    """
    Retrieve all orders placed by a specific customer, sorted newest first.

    Use this tool when a customer asks "what orders do I have?", "show my
    recent orders", or when you need to look up an order but only have the
    customer ID rather than an order ID.

    Args:
        customer_id: The customer identifier, e.g. "CUST-001".

    Returns:
        Dict with keys: customer_id, total_orders, orders (list of order dicts).
    """
    orders = get_orders_by_customer(customer_id)
    if not orders:
        return {
            "error": True,
            "message": f"No orders found for customer '{customer_id}'. Please verify the customer ID.",
        }
    return {
        "customer_id": customer_id,
        "total_orders": len(orders),
        "orders": orders,
    }


@mcp.tool()
def check_return_eligibility(order_id: str) -> dict:
    """
    Check whether a specific order is eligible for return under store policy.

    Policy rules applied (all must pass):
      1. Order status must be "delivered" (not processing, shipped, or already returned)
      2. Order must be within the 30-day return window from the order date
      3. Order must not contain Final Sale items

    Always call this tool BEFORE initiating a return, so the customer
    understands eligibility upfront.

    Args:
        order_id: The order ID to check, e.g. "ORD-1001".

    Returns:
        Dict with: eligible (bool), reason (str), and supporting details
        (order_date, days_remaining_in_window, etc.).
    """
    return _eligibility_check(order_id)


@mcp.tool()
def initiate_return(order_id: str, reason: str) -> dict:
    """
    Initiate a return for an eligible delivered order.

    This tool first re-validates eligibility, then marks the order status
    as "returned" in the database. No real payment processing occurs —
    this is a mock implementation.

    Only call this tool after the customer has explicitly confirmed they want
    to proceed with the return. Do NOT call it speculatively or without
    customer consent.

    Args:
        order_id: The order ID to return, e.g. "ORD-1001".
        reason:   Customer's stated reason for the return (required for records).
                  E.g. "Wrong size", "Changed my mind", "Item arrived damaged".

    Returns:
        Dict with: success (bool), order_id, message (confirmation or denial reason),
        and return_id (unique return reference number, if successful).
    """
    check = _eligibility_check(order_id)
    if not check["eligible"]:
        return {
            "success": False,
            "order_id": order_id,
            "message": check["reason"],
        }

    updated = set_order_status(order_id, "returned")
    if not updated:
        return {
            "success": False,
            "order_id": order_id,
            "message": "Database update failed. Please contact support.",
        }

    return_id = f"RET-{uuid.uuid4().hex[:8].upper()}"
    return {
        "success": True,
        "order_id": order_id,
        "return_id": return_id,
        "return_reason": reason,
        "message": (
            f"Return {return_id} has been initiated for order {order_id}. "
            "A prepaid shipping label will be emailed within 1 business day. "
            "Refunds are processed within 5–10 business days after the item is "
            "received and inspected. Refunds are issued to the original payment method."
        ),
    }


@mcp.tool()
def search_policy(query: str) -> dict:
    """
    Search the Fan Gear Store returns and refunds policy using semantic search.

    Use this tool to answer customer questions about policy — return windows,
    what items are returnable, how refunds work, exchange options, cancellations,
    defective items, etc. Do NOT rely on general knowledge; always fetch the
    actual policy text to ensure accuracy.

    Args:
        query: A natural-language question or keyword, e.g. "how long do I have
               to return an item?" or "can I return a customized jersey?"

    Returns:
        Dict with: query, top_results (list of {text, score} chunks),
        and combined_context (all results joined for easy LLM consumption).
    """
    searcher = get_searcher()
    results = searcher.search(query, top_k=3)
    return {
        "query": query,
        "top_results": results,
        "combined_context": "\n\n---\n\n".join(r["text"] for r in results),
    }


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    mcp.run()
